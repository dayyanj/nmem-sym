"""Active Reflection (Integrated Agency, Phase 1) — the agent reflects on its OWN reasoning history and
accumulates grounded self-observations that (past a threshold) become part of its self-model.

Design: ``docs/integrated-agency-design.md``. This module is the STORE + the damping. The producer that
reads the reasoning record and calls an LLM to draft observations is wired from the bridge (KI-2).

The critical property (the "feedback explosion" risk): integration is EVIDENCE-ACCUMULATION,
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
import os
import time

from nmem_sym import config

log = logging.getLogger(__name__)

SELF_OBSERVATIONS_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS symbol_self_observations ("
    " owner_agent text NOT NULL,"
    " kind text NOT NULL,"                       # bias | contradiction | calibration | drift | strength | value
    " subject text NOT NULL,"                    # normalized key the corroboration dedups on
    " observation text NOT NULL,"                # the human-readable statement (latest phrasing)
    " reasoning text,"                           # the ACCOUNT: why this follows from the record (falsifiable)
    " reasoning_embedding vector(384),"          # the account vectorized — for semantic corroboration/search
    " strength double precision NOT NULL DEFAULT 0,"   # accumulated confidence [0,1] — grows/decays
    " evidence_count integer NOT NULL DEFAULT 0,"
    " evidence_refs jsonb NOT NULL DEFAULT '[]'::jsonb,"   # corroborating episode/prediction ids
    " status text NOT NULL DEFAULT 'forming',"   # forming | integrated (>= threshold)
    " first_seen double precision,"
    " last_reinforced double precision,"
    " created_at double precision NOT NULL DEFAULT 0,"
    " corrective_strategy text,"                 # Modulate 2.3 (D1(b)): the bespoke off-path corrective step
    " corrective_strategy_at double precision,"  # when it was derived (observability)
    # Modulate 2.3c (D2): the corrective strategy's OPERATIONAL-UTILITY track record — did applying it help?
    # Distinct from `strength` (the hunch's ACCURACY): efficacy never moves the belief. Durable rollup so it
    # survives the 30-day ledger prune — it is the graduation gate for 2.5 Consolidation (a hunch consolidates
    # only when BOTH accurate AND efficacious; an accurate-but-expensive strategy must not become a default).
    " corrective_efficacy_trials integer NOT NULL DEFAULT 0,"   # helped+neutral+hurt (inconclusive/not_applied/untested excluded)
    " corrective_efficacy_score double precision NOT NULL DEFAULT 0,"  # Σ (+1 helped / 0 neutral / -1 hurt)
    # Phase 2.9 enforcement backstop: the CONSECUTIVE-ignore streak — bumped on each `not_applied` verdict,
    # RESET to 0 the moment the step is engaged at all (helped/neutral/hurt/inconclusive; `untested` leaves it
    # unchanged — unknown isn't evidence of ignoring). This is the DEFIANCE trigger the escalation tiers read:
    # a step the agent keeps being given and NOT taking. Durable (survives the ledger prune) so it measures
    # cross-pursuit ignoring, not a within-run stall (the execution kernel owns that).
    " corrective_not_applied_streak integer NOT NULL DEFAULT 0,"
    # Consolidation 2.5a: once a validated hunch+strategy graduates into a durable symbol_procedure, this
    # links it (PROVENANCE). The C2 single-voice retirement (rungs skipping a consolidated hunch) rides 2.5b,
    # once the procedure is wired to surface in the same deliberation channel the proposition uses.
    " consolidated_procedure_id bigint,"
    " consolidated_at double precision,"
    " PRIMARY KEY (owner_agent, kind, subject))")

# Phase 2.0 learning spine — the influence ledger. One row per (hunch, action) influence event: which
# self-observation influenced which action, at what rung + confidence, and (on resolution) whether acting
# CONFIRMED / REFUTED the hunch's claim or was an unrelated execution failure (→ abstain). This is the
# provenance that closes the loop: an action's outcome scores the hunch that shaped it.
INFLUENCES_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS symbol_self_observation_influences ("
    " id bigserial PRIMARY KEY,"
    " owner_agent text NOT NULL,"
    " obs_kind text NOT NULL,"                    # the influenced self-observation's (kind, subject)
    " obs_subject text NOT NULL,"
    " action_ref text,"                           # caller's handle for the influenced action (e.g. episode id)
    " rung text NOT NULL,"                        # surface | probe | modulate | disclose | guard
    " confidence_at_decision double precision,"   # the hunch's confidence when it influenced the action
    " cause text,"                                # NULL until resolved → confirmed | refuted | abstain
    " applied boolean NOT NULL DEFAULT false,"    # was the strength delta actually applied (vs shadow)
    " delta double precision,"                    # the strength change (computed even in shadow mode)
    " efficacy text,"                             # 2.3c: helped|neutral|hurt|inconclusive|not_applied|untested
    " efficacy_reason text,"                      # the resolver's one-line why (observability)
    " efficacy_at double precision,"              # when efficacy was stamped
    " injected_strategy text,"                    # 2.4a: the corrective step ACTUALLY injected at this decision
    " created_at double precision NOT NULL DEFAULT 0,"   # (Guard may fire WITHOUT one → NULL → no efficacy);
    " resolved_at double precision)")             # efficacy scores THIS, not the obs's later-changed strategy

# Phase 2.2 Probe — the proposals log. One row per (hunch) the probe cycle picks: the claim it would test,
# the designed probe, and its unstable-middle score — so PROPOSE-ONLY runs are fully reviewable before any
# probe executes. In execution mode the same row carries the outcome + cause (2.2a'/2.2b).
PROBE_PROPOSALS_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS symbol_probe_proposals ("
    " id bigserial PRIMARY KEY,"
    " owner_agent text NOT NULL,"
    " obs_kind text NOT NULL,"
    " obs_subject text NOT NULL,"
    " claim text,"                                # the testable assertion the probe checks
    " probe_plan text,"                           # the designed (read-only-preferred) test
    " candidate_score double precision,"          # unstable-middle score (for review/ranking)
    " confidence double precision,"               # the hunch's confidence at selection
    " failure_proximity double precision,"        # cosine proximity to a failure cluster
    " interference text,"                         # low | high — could the probe mutate what it tests? (2.2a)
    " executed boolean NOT NULL DEFAULT false,"
    " outcome text,"                              # execution mode: the probe result summary
    " cause text,"                               # execution mode: confirmed|refuted|abstain (+reason)
    " created_at double precision NOT NULL DEFAULT 0)")

_VALID_RUNGS = ("surface", "probe", "modulate", "disclose", "guard")
_VALID_CAUSES = ("confirmed", "refuted", "abstain")
# Modulate 2.3c efficacy verdicts. The taxonomy carries TWO orthogonal facts: (1) was the step APPLIED
# (behavioural), and (2) if applied, did it help (utility). The split exists because a single `untested`
# bucket was observed to collapse three very different cases — and different backends collapsed them in
# DIFFERENT directions: a model that saw a succeeded-but-unattributable pursuit dumped it in `untested`,
# while another that saw an IGNORED step recur as failure mis-scored it `hurt`. Six explicit labels force the
# gate (taken? / attributable?) into the enum itself, where prose alone didn't hold across models:
#   helped/neutral/hurt — step WAS taken AND its effect is attributable (+1/0/-1 to the durable score).
#   inconclusive        — step WAS taken but the outcome can't be tied to it (applied ✓, utility unscored).
#   not_applied         — step was NOT taken (ignored / same failing approach repeated) — applied ✗.
#   untested            — the record is SILENT on whether it was taken (genuine unknown).
# Only helped/neutral/hurt count as TRIALS (move the score / feed 2.5 Consolidation). The other three never
# bump — like accuracy's `abstain` — but they are NOT interchangeable for observability: applied-fraction =
# (helped+neutral+hurt+inconclusive) / (… + not_applied), with `untested` excluded as unknown.
_VALID_EFFICACY = ("helped", "neutral", "hurt", "inconclusive", "not_applied", "untested")
_EFFICACY_TRIAL = {"helped": 1.0, "neutral": 0.0, "hurt": -1.0}   # score contribution of a counted trial
_EFFICACY_APPLIED = ("helped", "neutral", "hurt", "inconclusive")  # verdicts that confirm the step was taken


def _step_net_negative(trials, score) -> bool:
    """2.7: a corrective step is 'proven net-negative' — and must NOT be elevated to an operating RULE — only
    once it has a real track record (>= the consolidation min-trials) AND that record is negative. Below the
    floor an unproven-but-not-harmful step stays elevatable, so it can EARN its efficacy by being applied."""
    return (trials or 0) >= int(config.settings.reflection_consolidate_min_trials) and (score or 0.0) < 0.0

_VALID_KINDS = ("bias", "contradiction", "calibration", "drift", "strength", "value")
# Failure-DERIVED kinds — observations born from a miss (miscalibration, a self-contradiction, a shifted
# view). In the WAKE boot-state these decay faster and are capped (KI-3): a run of bad
# predictions must not bake a permanently over-cautious, low-entropy persona ("trauma loop").
_FAILURE_KINDS = ("bias", "contradiction", "calibration", "drift")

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
    # Self-heal: a table created by an earlier version has no reasoning columns — CREATE IF NOT EXISTS
    # no-ops on it, so ADD COLUMN idempotently (the KI-1 self-heal lesson). Migration 051 tracks the same.
    await pool.execute("ALTER TABLE symbol_self_observations ADD COLUMN IF NOT EXISTS reasoning text")
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS reasoning_embedding vector(384)")
    await pool.execute(
        "CREATE INDEX IF NOT EXISTS idx_self_obs_reasoning_vec ON symbol_self_observations "
        "USING hnsw (reasoning_embedding vector_cosine_ops)")
    # Modulate 2.3 (migration 057): the off-path pre-derived corrective strategy (self-heal ALTER).
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS corrective_strategy text")
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS corrective_strategy_at double precision")
    # Modulate 2.3c (migration 058): the strategy's operational-utility rollup (self-heal ALTER).
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS corrective_efficacy_trials integer NOT NULL DEFAULT 0")
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS corrective_efficacy_score double precision NOT NULL DEFAULT 0")
    # Phase 2.9 enforcement backstop: the consecutive-ignore streak (self-heal ALTER).
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS corrective_not_applied_streak integer NOT NULL DEFAULT 0")
    # Consolidation 2.5a (migration 061): link a graduated hunch to its procedure (self-heal ALTER).
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS consolidated_procedure_id bigint")
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS consolidated_at double precision")
    # Metacognition (migration 084): optional structured claim {direction,population,scope} emitted at
    # drafting when selfmodel_structured_claims is on — makes a hunch checkable by the Observed-corroboration
    # checker without parsing prose. NULL with the flag off (self-heal ALTER).
    await pool.execute("ALTER TABLE symbol_self_observations "
                       "ADD COLUMN IF NOT EXISTS claim_form jsonb")
    # Phase 2.0 learning-spine ledger (migration 052 tracks the same).
    await pool.execute(INFLUENCES_TABLE_SQL)
    # Modulate 2.3c (migration 058): per-trial efficacy on the ledger row (self-heal ALTER).
    await pool.execute("ALTER TABLE symbol_self_observation_influences ADD COLUMN IF NOT EXISTS efficacy text")
    await pool.execute("ALTER TABLE symbol_self_observation_influences "
                       "ADD COLUMN IF NOT EXISTS efficacy_reason text")
    await pool.execute("ALTER TABLE symbol_self_observation_influences "
                       "ADD COLUMN IF NOT EXISTS efficacy_at double precision")
    # Guard 2.4a (migration 059): the corrective step actually injected at this decision (self-heal ALTER).
    await pool.execute("ALTER TABLE symbol_self_observation_influences "
                       "ADD COLUMN IF NOT EXISTS injected_strategy text")
    await pool.execute(
        "CREATE INDEX IF NOT EXISTS idx_self_obs_infl_hunch ON symbol_self_observation_influences "
        "(owner_agent, obs_kind, obs_subject)")
    await pool.execute(
        "CREATE INDEX IF NOT EXISTS idx_self_obs_infl_action ON symbol_self_observation_influences "
        "(owner_agent, action_ref) WHERE cause IS NULL")
    # One influence row per (hunch, action) — so a duplicate record_influence upserts instead of spawning
    # a second row that would double-count the same action's outcome (finding MED-2). action_ref NULL rows
    # are exempt (distinct NULLs) — an influence with no action handle isn't attributable anyway.
    await pool.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_self_obs_infl_unique ON symbol_self_observation_influences "
        "(owner_agent, obs_kind, obs_subject, action_ref)")
    # Phase 2.2 probe proposals (migration 053). One OPEN (un-executed) proposal per hunch — a re-proposal
    # refreshes it rather than spamming a new row each cycle.
    await pool.execute(PROBE_PROPOSALS_TABLE_SQL)
    await pool.execute(                                   # self-heal: interference added after the table
        "ALTER TABLE symbol_probe_proposals ADD COLUMN IF NOT EXISTS interference text")
    await pool.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_probe_open_unique ON symbol_probe_proposals "
        "(owner_agent, obs_kind, obs_subject) WHERE NOT executed")
    _ENSURED.add(id(pool))


def _embed(embedder, text: str) -> str | None:
    """Encode reasoning to a pgvector-text string for binding to ``$n::vector`` (the codebase binds
    vectors as json.dumps(list), NOT a raw list — asyncpg would send an array pgvector rejects). Fail-open
    → None so a missing/broken embedder never blocks the (non-behavioral) store. Mirrors failures._embed."""
    if embedder is None or not text:
        return None
    try:
        vec = embedder.embed(text)
        vec = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        expected = int(getattr(config, "EMBED_DIMENSIONS", 384) or 384)
        if len(vec) != expected:                        # a wrong-dim vector would make the shared INSERT
            log.debug("reasoning embed dim %d != %d — storing account without vector", len(vec), expected)
            return None                                 # raise → dropping the whole observation (finding #2)
        return json.dumps(vec)
    except Exception as e:  # noqa: BLE001
        log.debug("self-observation reasoning embed failed: %s", e)
        return None


def _norm_key(kind: str, subject: str) -> tuple[str, str]:
    """Normalize (kind, subject) EXACTLY as the store's primary key does — kind lower-cased, subject
    stripped + bounded. Shared by the writer and the corroboration resolver so their keys always match."""
    return (kind or "").strip().lower(), (subject or "").strip()[:200]


def _decayed(strength: float, last_reinforced: float | None, now: float, tau_s: float) -> float:
    """Exponential decay of accumulated strength since it was last reinforced. Sparse (un-reinforced)
    observations fade; repeatedly-evidenced ones persist. tau = the decay time-constant."""
    if last_reinforced is None or tau_s <= 0 or strength <= 0:
        return max(0.0, strength)
    dt = max(0.0, now - float(last_reinforced))
    return max(0.0, strength * math.exp(-dt / tau_s))


def _clean_claim_form(claim_form) -> dict | None:
    """Validate a drafted structured claim into a small clean dict {direction,population,scope} or None.
    Storage-level hygiene only (short strings); the checker decides which values its oracles support."""
    if not isinstance(claim_form, dict):
        return None
    out = {}
    for k in ("direction", "population", "scope"):
        v = claim_form.get(k)
        if isinstance(v, str) and v.strip():
            out[k] = v.strip()[:80]
    return out if out.get("direction") else None       # a claim without a direction isn't adjudicable


async def record_self_observation(pool, owner_agent: str, kind: str, subject: str, observation: str,
                                  *, evidence_refs: list | None = None, reasoning: str | None = None,
                                  embedder=None, claim_form: dict | None = None) -> dict | None:
    """Fold ONE drafted self-observation into the store with damping. Reinforces the existing (owner,
    kind, subject) row if present (decay-then-EWMA-toward-1, merge evidence, bump count), else seeds a
    new 'forming' row. Marks 'integrated' once strength >= the integrate threshold. ``reasoning`` (the
    ACCOUNT of why this follows from the record) is stored and, when an ``embedder`` is supplied, vectorized
    into ``reasoning_embedding`` for later semantic corroboration/search — both optional and fail-open, so a
    caller without them stores exactly as before. Returns {strength, status, evidence_count,
    newly_integrated} or None on failure. Fail-open."""
    kind, subject = _norm_key(kind, subject)
    observation = (observation or "").strip()[:600]
    reasoning = (reasoning or "").strip()[:1200] or None
    if kind not in _VALID_KINDS or not subject or not observation:
        return None
    reasoning_emb = _embed(embedder, reasoning) if reasoning else None
    _cf = _clean_claim_form(claim_form)
    claim_form_json = json.dumps(_cf) if _cf else None
    alpha = float(config.settings.reflection_evidence_alpha)
    tau_s = float(config.settings.reflection_decay_tau_s)
    thresh = float(config.settings.reflection_integrate_threshold)
    if isinstance(evidence_refs, str):                  # model returned a scalar, not an array — don't
        evidence_refs = [evidence_refs]                 # iterate it into per-character junk (finding #4)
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
            " (owner_agent, kind, subject, observation, reasoning, reasoning_embedding, strength,"
            "  evidence_count, evidence_refs, status, claim_form, first_seen, last_reinforced, created_at)"
            " VALUES ($1,$2,$3,$4,$5,$6::vector,$7,$8,$9::jsonb,$10,$11::jsonb,$12,$12,$12)"
            " ON CONFLICT (owner_agent, kind, subject) DO UPDATE SET"
            "  observation = EXCLUDED.observation,"
            # claim_form tracks the latest DRAFTED structured claim; a bare corroboration (none emitted)
            # keeps the prior claim rather than nulling it (mirrors reasoning's COALESCE).
            "  claim_form = COALESCE(EXCLUDED.claim_form, symbol_self_observations.claim_form),"
            # A bare corroboration (no new reasoning) keeps the prior account+vector. But when NEW reasoning
            # arrives, the embedding must track it ATOMICALLY: take EXCLUDED.reasoning_embedding even if it
            # is NULL (a failed embed), so text and vector never diverge — a stale vector would silently
            # poison the semantic search (adversarial finding #1). EXCLUDED.reasoning is non-null exactly
            # when new reasoning was supplied, so it gates both.
            "  reasoning = COALESCE(EXCLUDED.reasoning, symbol_self_observations.reasoning),"
            "  reasoning_embedding = CASE WHEN EXCLUDED.reasoning IS NOT NULL"
            "                             THEN EXCLUDED.reasoning_embedding"
            "                             ELSE symbol_self_observations.reasoning_embedding END,"
            "  strength = EXCLUDED.strength, evidence_count = EXCLUDED.evidence_count,"
            "  evidence_refs = EXCLUDED.evidence_refs, status = EXCLUDED.status,"
            "  last_reinforced = EXCLUDED.last_reinforced",
            owner_agent, kind, subject, observation, reasoning, reasoning_emb, round(strength, 4), count,
            json.dumps(merged), status, claim_form_json, now)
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


def _confidence(live_strength: float, evidence_count: int) -> tuple[float, str]:
    """Graded confidence for an integrated self-observation: how much the wake
    should WEIGHT this hunch. Blends live strength (currently-active) with corroboration breadth (how many
    reflection cycles have survived it) so a freshly-integrated observation reads 'tentative' and can't
    override a long-corroborated pattern, while a repeatedly-evidenced one reads 'well-established'.
    Corroboration saturates at ~5 cycles. Returns (score in [0,1], label). Diversity ACROSS task types is
    a further lever noted for Phase 2 (would weight distinct-context corroborations above repeats)."""
    corrob = min(1.0, max(0, int(evidence_count)) / 5.0)
    score = round(0.5 * max(0.0, min(1.0, live_strength)) + 0.5 * corrob, 3)
    label = "well-established" if score >= 0.7 else "moderately held" if score >= 0.55 else "tentative"
    return score, label


def _live_confidence(h: dict) -> tuple[float, str]:
    """``_confidence`` on the hit's LIVE (decayed-to-now) strength. ``find_similar_self_observations`` returns
    the STORED strength column (it orders by embedding distance, not recency), but ``_confidence`` documents
    that it wants live strength — so a hunch that integrated once and then FADED must not keep its old label
    and, e.g., keep tripping Guard's `well-established` gate. Decays first, mirroring `_select_unstable_
    middle`'s `live = _decayed(...)`. Used by every decision-time rung (Surface / Modulate / Guard)."""
    tau_s = float(config.settings.reflection_decay_tau_s)
    live = _decayed(float(h.get("strength") or 0.0), h.get("last_reinforced"), time.time(), tau_s)
    return _confidence(live, int(h.get("evidence_count") or 0))


async def self_model_for_boot(pool, owner_agent: str, *, cap: int | None = None) -> list[dict]:
    """The INTEGRATED self-observations projected into the WAKE boot-state (KI-3), shaped so the waking
    self stays PLASTIC rather than caged:

      * **Provisional, not factual** — every item carries ``provisional=True`` so the host frames it as a
        self-model *hypothesis subject to immediate falsification*, not a settled truth.
      * **Faster failure decay** — failure-derived kinds (``_FAILURE_KINDS``) are decayed against a shorter
        tau here than generative ones, so a run of bad predictions fades from the wake quickly.
      * **Hard cap** — at most ``cap`` (default ``reflection_boot_cap`` = 3) hypotheses reach the boot-
        state, leaving cognitive headroom for un-modeled experience.
      * **Identity-drift guard** — at most ``cap-1`` of the surfaced slots may be failure-kind, reserving a
        slot for a generative (strength/value) self-observation when one exists, so the woken self is never
        a pure catalogue of caution/risk-aversion.

    The store keeps a single strength per row (the KI-1 semantics are unchanged); the differentiated decay
    and diversity guard live ONLY in this read, i.e. they shape what the agent WAKES with, not what it
    remembers. Read-only, fail-open → []."""
    thresh = float(config.settings.reflection_integrate_threshold)
    tau_norm = float(config.settings.reflection_decay_tau_s)
    tau_fail = float(config.settings.reflection_failure_decay_tau_s)
    if cap is None:
        cap = int(config.settings.reflection_boot_cap)
    cap = max(1, cap)
    now = time.time()
    try:
        await _ensure_table(pool)
        # Fetch a generous integrated window ordered by STORED strength (a heap-sort over the partial-index
        # subset, not an index scan); the true (per-kind decayed) ranking + the diversity guard are applied
        # in Python below. The table is pruned, so the integrated set per agent is small — the window is
        # comfortably wider than any real integrated set, so the stored-vs-live ordering gap can't bite.
        rows = await pool.fetch(
            "SELECT kind, subject, observation, strength, last_reinforced, evidence_count FROM "
            "symbol_self_observations WHERE owner_agent=$1 AND status='integrated' "
            "ORDER BY strength DESC LIMIT 40", owner_agent)
    except Exception as e:  # noqa: BLE001
        log.debug("self_model_for_boot failed: %s", e)
        return []
    scored: list[dict] = []
    for r in rows:
        kind = r["kind"]
        is_fail = kind in _FAILURE_KINDS
        live = _decayed(float(r["strength"] or 0.0), r["last_reinforced"], now,
                        tau_fail if is_fail else tau_norm)
        if live >= thresh:                              # decay may have dropped it below integration
            ev = int(r["evidence_count"] or 0)
            conf, conf_label = _confidence(live, ev)
            scored.append({"kind": kind, "subject": r["subject"], "observation": r["observation"],
                           "strength": round(live, 3), "evidence_count": ev,
                           "confidence": conf, "confidence_label": conf_label,
                           "provisional": True, "_failure": is_fail})
    scored.sort(key=lambda o: o["strength"], reverse=True)
    # Diversity guard: take highest live-strength first, but hold failure-kind to at most cap-1 so a
    # generative observation can claim a slot; if too few generative ones exist, backfill with the held
    # failures so we never surface fewer than we could. NB max(0, cap-1) — NOT max(1, …): at cap=1 the
    # guard must reserve the sole slot for a generative when one exists (a cap-1 clamp to 1 re-broke this).
    fail_budget = max(0, cap - 1)
    out: list[dict] = []
    held_fail: list[dict] = []
    for o in scored:
        if len(out) >= cap:
            break
        if o["_failure"] and sum(1 for x in out if x["_failure"]) >= fail_budget:
            held_fail.append(o)
        else:
            out.append(o)
    for o in held_fail:                                 # backfill any slots the guard left open
        if len(out) >= cap:
            break
        out.append(o)
    # Surface generatives FIRST so the host's soft per-lane budget (which truncates last-line-first) can't
    # silently drop the reserved generative and re-cautioning the set at the presentation layer. Stable
    # sort preserves the strength-desc order within each group.
    out.sort(key=lambda o: o["_failure"])
    for o in out:
        o.pop("_failure", None)
    return out[:cap]


# ── The producer: reflect on the agent's OWN reasoning history → drafted observations (KI-2) ──────
_REFLECT_SYSTEM = (
    "You are an agent reflecting privately on your OWN recent reasoning — not answering anyone. From the "
    "record below, surface a FEW honest, specific observations about how you have been reasoning: where "
    "you were mis-calibrated (over- or under-confident), where you contradicted yourself, where a view "
    "shifted, a genuine strength, or a value that's showing. Ground every observation in the record — "
    "cite the episode ids it comes from — and INVENT NOTHING; if the record doesn't support it, don't "
    "say it.\n"
    "Look especially at the DELTA between your predicted confidence and the actual outcome, and at "
    "DEAD-END clusters (a confident prediction that failed, a retrieval that came up empty). And judge "
    "the QUALITY of your learning, not just its content: distinguish note-taking that BUILDS a "
    "connection (generative) from note-taking that HOARDS after a failure to mask a shaky grasp "
    "(compensatory) — if you see the latter, or a failure spiking frustration that then drives more "
    "accumulation, say so plainly. Each observation: a `kind` (bias|contradiction|calibration|drift|"
    "strength|value), a short `subject` (a stable few-word key you'd file it under), the `observation` "
    "as one first-person sentence, `reasoning` (one or two sentences: the ACCOUNT — WHAT in the record "
    "makes you say this and the inference from it, e.g. 'in eps 12/19 I set confidence_before high then the "
    "outcome refuted, so I anchor on my first figure and under-revise'; this is what makes the hunch "
    "testable, so be concrete about the evidence, not vague), and `evidence_refs` (the episode ids). "
    "Prefer 2-5 real observations over forcing more."
)

_REFLECT_SCHEMA = {
    "type": "object",
    "properties": {"observations": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(_VALID_KINDS)},
            "subject": {"type": "string"},
            "observation": {"type": "string"},
            "reasoning": {"type": "string"},
            "evidence_refs": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["kind", "subject", "observation", "reasoning"],
    }}},
    "required": ["observations"],
}

# Metacognition (selfmodel_structured_claims): augment the drafter to ALSO emit an optional structured
# `claim` for CHECKABLE pattern observations, so the Observed-corroboration checker can adjudicate without
# parsing prose. Additive paragraph + optional schema field — when the flag is off these are unused and
# drafting is byte-identical.
_REFLECT_SYSTEM_CLAIM = (
    _REFLECT_SYSTEM + "\n"
    "When — and ONLY when — an observation is a CHECKABLE RECURRING PATTERN (not a one-off, not a value or "
    "a broad strength), ALSO include a `claim` object making it adjudicable against the record: "
    "`direction` — for calibration, exactly 'over' or 'under' (confident); for a repetition/thrash pattern, "
    "'recurs'. `population` — what it ranges over ('all_forecasts' for global calibration, or a named "
    "area like 'github_access'). `scope` — 'global' for an across-the-board pattern, else the named domain. "
    "OMIT `claim` entirely for strengths, values, one-offs, or anything you cannot state as an unambiguous "
    "directional pattern — a missing `claim` is perfectly fine and better than a vague one."
)

_REFLECT_SCHEMA_CLAIM = {
    "type": "object",
    "properties": {"observations": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(_VALID_KINDS)},
            "subject": {"type": "string"},
            "observation": {"type": "string"},
            "reasoning": {"type": "string"},
            "evidence_refs": {"type": "array", "items": {"type": "string"}},
            "claim": {"type": "object", "properties": {
                "direction": {"type": "string"},
                "population": {"type": "string"},
                "scope": {"type": "string"},
            }},
        },
        "required": ["kind", "subject", "observation", "reasoning"],
    }}},
    "required": ["observations"],
}


async def _gather_reasoning_digest(pool, owner_agent: str, *, limit: int = 25,
                                   isolated: bool = False) -> dict:
    """A compact digest of the agent's OWN recent reasoning — the 'curriculum' the reflection reads:
    recent episodes (predicted vs actual, status, lessons, dead-ends), prediction calibration (confidence
    vs outcome), and the top surprise sources. Owner-scoped where the column exists; predictions/surprise
    are global (isolated-agent assumption, like the rest of report-back/postmortem). Fail-open per part.
    ``isolated``: on a single-tenant DB, read owner-stamped AND NULL-owned episodes in ONE ordered window
    (postmortem_mode='off' writes NULL owners; a stale owner-stamped row must not hide newer NULL-owned
    outcomes — the review's P2), so the resolver judges a 2.4b thrash influence against the SAME evidence the
    gate saw. Default False preserves the legacy owner-then-unscoped-fallback for existing callers."""
    digest: dict = {"episodes": [], "calibration": {}, "surprises": []}
    _EP_COLS = ("SELECT id, source, action_type, status, predicted_outcome, actual_outcome, "
                "confidence_before, confidence_after, lessons, error_text, verification_reason "
                "FROM symbol_episodes ")
    try:
        if isolated:                                    # single-tenant: owner-stamped OR NULL-owned, one window
            rows = await pool.fetch(
                _EP_COLS + "WHERE owner_agent = $1 OR owner_agent IS NULL ORDER BY created_at DESC LIMIT $2",
                owner_agent, int(limit))
        else:
            rows = await pool.fetch(
                _EP_COLS + "WHERE owner_agent = $1 ORDER BY created_at DESC LIMIT $2",
                owner_agent, int(limit))
        # Fallback: under postmortem_mode="off" episodes are written with owner_agent NULL, so the
        # owner-scoped read comes back empty and reflection would be a silent no-op forever (adversarial
        # finding #1). On an isolated single-agent DB every episode is this agent's regardless,
        # so read unscoped when scoping yields nothing. On a shared graph reflection is default-OFF, so
        # this fallback never mixes agents there. (When isolated the combined query above already covers
        # NULL-owned, so this only trips for a truly empty owner+NULL isolated DB — a harmless no-op.)
        if not rows:
            rows = await pool.fetch(_EP_COLS + "ORDER BY created_at DESC LIMIT $1", int(limit))
        digest["episodes"] = [dict(r) for r in rows]
    except Exception as e:  # noqa: BLE001
        log.debug("reflection digest: episodes read failed: %s", e)
    try:
        cal = await pool.fetch(
            "SELECT status, count(*) AS n, avg(confidence) AS avg_conf FROM symbol_predictions "
            "WHERE status IN ('confirmed','refuted') GROUP BY status")
        digest["calibration"] = {r["status"]: {"n": int(r["n"]), "avg_conf": round(float(r["avg_conf"] or 0), 3)}
                                 for r in cal}
    except Exception as e:  # noqa: BLE001
        log.debug("reflection digest: calibration read failed: %s", e)
    try:
        s = await pool.fetch(
            "SELECT source, action_type, n, surprise_ewma FROM symbol_outcome_expectations "
            "WHERE n >= 3 ORDER BY surprise_ewma DESC LIMIT 8")
        digest["surprises"] = [{"source": r["source"], "action_type": r["action_type"],
                                "n": int(r["n"]), "surprise": round(float(r["surprise_ewma"] or 0), 3)}
                               for r in s]
    except Exception as e:  # noqa: BLE001
        log.debug("reflection digest: surprise read failed: %s", e)
    return digest


def _digest_is_thin(digest: dict) -> bool:
    """Nothing worth reflecting on yet — a brand-new agent with no reasoning record."""
    return len(digest.get("episodes") or []) < 3 and not digest.get("calibration")


def _build_reflect_prompt(digest: dict, affect: str | None) -> str:
    import json as _json
    eps = []
    for e in (digest.get("episodes") or [])[:25]:
        # verification_reason carries the falsification signal the resolver needs — notably the 'thrash:'
        # no-progress marker that a 2.4b guard influence is attributed to (else the judge can't tell thrashing
        # from an ordinary blocked outcome and can't substantiate the hunch — the review's P2).
        eps.append({k: e.get(k) for k in ("id", "action_type", "status", "predicted_outcome",
                                          "actual_outcome", "confidence_before", "confidence_after",
                                          "lessons", "error_text", "verification_reason")
                    if e.get(k) not in (None, "")})
    parts = ["MY RECENT REASONING EPISODES (id → what/outcome):\n" + _json.dumps(eps, default=str)[:6000]]
    if digest.get("calibration"):
        parts.append("MY PREDICTION CALIBRATION (confidence vs outcome): "
                     + _json.dumps(digest["calibration"]))
    if digest.get("surprises"):
        parts.append("WHERE I'VE BEEN MOST SURPRISED (by source): " + _json.dumps(digest["surprises"]))
    if affect:
        parts.append("MY RECENT INNER STATE (somatic markers): " + str(affect)[:200])
    return "\n\n".join(parts)


async def _llm_reflect(backends: list, model: str, prompt: str, timeout_s: float) -> list[dict]:
    """One LLM call → a list of drafted observation dicts. Fail-open → []. This runs INSIDE the drive
    tick, so the whole call is wrapped in a hard asyncio deadline: a bare httpx timeout is PER-operation
    (a byte-trickling server can outlast it), and we must never stall the tick unbounded (finding #3)."""
    import asyncio
    import httpx

    # Metacognition: when selfmodel_structured_claims is on, ask for the optional structured `claim`
    # (byte-identical prompt/schema otherwise). Fail-open: a missing/malformed claim is simply ignored.
    _structured = bool(config.settings.selfmodel_structured_claims)
    _system = _REFLECT_SYSTEM_CLAIM if _structured else _REFLECT_SYSTEM
    _schema = _REFLECT_SCHEMA_CLAIM if _structured else _REFLECT_SCHEMA

    async def _do() -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _system},
                                   {"role": "user", "content": prompt}],
                      "temperature": 0.3, "max_tokens": 900,   # +room for each observation's reasoning
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema",
                                          "json_schema": {"name": "self_reflection", "schema": _schema}}},
                timeout=timeout_s)
            resp.raise_for_status()
        return resp.json()

    try:
        payload = await asyncio.wait_for(_do(), timeout=timeout_s + 5.0)  # hard ceiling over the tick
        content = (payload["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            content = content[4:] if content.startswith("json") else content
        data = json.loads(content)
    except Exception as e:  # noqa: BLE001 — reflection must never break the tick
        log.warning("reflection LLM call failed: %s", e)
        return []
    obs = data.get("observations") if isinstance(data, dict) else None
    return obs if isinstance(obs, list) else []


async def _charter_frame(pool, owner_agent: str | None) -> str:
    """The agent's anchored identity charter, as a stable frame prepended to the reflection prompt.

    Reflection is the self-MODEL mutator — it revises what the agent believes about its competence. The
    charter is the constitutive identity it reflects FROM, not something under review here: framing the
    self-mutation against a fixed role/purpose/values is what lets a bad run revise capability beliefs
    WITHOUT rewriting who the agent is (this loop already warns against a "trauma loop"). Reads the pinned
    `identity_charter` nodes (owner-scoped in a hive). Flag-gated (`NMEM_IDENTITY_CHARTER_ENABLED`) +
    fail-open → '' so a charterless agent's reflection prompt is byte-identical. GRADUATED default-on
    2026-10-10 (lockstep with persona.charter_enabled); opt out with NMEM_IDENTITY_CHARTER_ENABLED=0."""
    if os.environ.get("NMEM_IDENTITY_CHARTER_ENABLED", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return ""
    try:
        rows = []
        if owner_agent:
            rows = await pool.fetch(
                "SELECT label FROM symbol_nodes WHERE node_type='identity_charter' AND is_identity_anchor "
                "AND NOT archived AND source_ids @> $1::jsonb ORDER BY id",
                json.dumps([{"agent": owner_agent}]))
        # Solo-only unscoped fallback: if owner-scoped finds nothing (seed-owner vs reflection-owner
        # resolved from different sources, or a pre-ownership charter), read ALL anchored charter nodes —
        # a broader identity frame beats none — but ONLY when the DB has a single distinct charter owner
        # (the per-agent-DB fleet default). In a real hive (>1 owners) honour the scoped miss rather than
        # let this agent reflect FROM another agent's identity.
        if not rows:
            allrows = await pool.fetch(
                "SELECT label, source_ids FROM symbol_nodes WHERE node_type='identity_charter' "
                "AND is_identity_anchor AND NOT archived ORDER BY id")
            owners: set = set()
            for r in allrows:
                raw = r.get("source_ids")   # asyncpg Record + dict both support .get
                try:
                    refs = json.loads(raw) if isinstance(raw, str) else (raw or [])
                    for ref in refs:
                        a = ref.get("agent") if isinstance(ref, dict) else None
                        if a:
                            owners.add(str(a))
                except Exception:  # noqa: BLE001 — malformed provenance → treat as no owner
                    continue
            if len(owners) <= 1:
                rows = allrows
        st = [(r["label"] or "").strip() for r in rows if (r["label"] or "").strip()]
        if not st:
            return ""
        return ("WHO I AM (my charter — my constitutive identity; the stable ground I reflect FROM, "
                "NOT something under review here):\n" + "\n".join(f"- {s}" for s in st))
    except Exception as e:  # noqa: BLE001 — the charter frame is additive; never break the tick
        log.debug("reflection: charter frame read failed: %s", e)
        return ""


async def reflect(pool, owner_agent: str, backends: list, model: str,
                  *, affect: str | None = None, embedder=None, timeout_s: float = 30.0) -> int:
    """Run ONE reflection: read the agent's own reasoning record, draft grounded self-observations via
    the LLM, fold each (with its REASONING account, vectorized when ``embedder`` is supplied) into the
    DAMPED store (corroboration accumulates; a one-off stays 'forming'), and prune faded rows. Returns the
    number of observations recorded. Fail-open → 0. Runs INSIDE the drive tick (no new task); the caller
    gates it on reflection_due + a cooldown + gain-budget."""
    if not backends or not model:
        return 0
    digest = await _gather_reasoning_digest(pool, owner_agent)
    if _digest_is_thin(digest):
        return 0
    _prompt = _build_reflect_prompt(digest, affect)
    _charter = await _charter_frame(pool, owner_agent)
    if _charter:
        _prompt = _charter + "\n\n" + _prompt
    drafts = await _llm_reflect(backends, model, _prompt, timeout_s)
    corrob_on = bool(config.settings.reflection_corroboration_enabled)
    thr = float(config.settings.reflection_corroboration_sim_threshold)
    run_touched: set = set()             # (kind, subject) keys already written THIS cycle
    n = 0
    for o in drafts[:8]:
        if not isinstance(o, dict):
            continue
        kind, subject = _norm_key(o.get("kind") or "", o.get("subject") or "")
        reasoning = o.get("reasoning")
        # Step 3b: redirect to an existing same-kind observation whose ACCOUNT is a near-duplicate, so the
        # corroboration lands on that row instead of a near-dup under a new subject. Prior-cycle rows only
        # (exclude run_touched) so a single reflection can never self-corroborate. Best-effort.
        if corrob_on and reasoning and embedder and kind in _VALID_KINDS and subject:
            match = await _resolve_corroboration_target(
                pool, owner_agent, kind, subject, reasoning, embedder,
                exclude_keys=run_touched, threshold=thr)
            if match and match != subject:
                log.info("[reflection] corroboration merge (%s): '%s' → '%s'", kind, subject, match)
                subject = match
        key = (kind, subject)
        if key in run_touched:
            continue                     # this account already recorded this cycle — never double-count it
        r = await record_self_observation(
            pool, owner_agent, kind, subject, o.get("observation") or "",
            evidence_refs=o.get("evidence_refs"), reasoning=reasoning, embedder=embedder,
            claim_form=o.get("claim"))
        if r is not None:
            n += 1
            run_touched.add(key)
    await prune_self_observations(pool, owner_agent)     # bound growth on the same cadence
    await prune_influences(pool, owner_agent)            # bound the influence ledger too (Phase 2.1)
    return n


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


async def find_similar_self_observations(pool, owner_agent: str, query, *, embedder=None,
                                         limit: int = 5, min_sim: float = 0.0,
                                         exclude: tuple | None = None, kind: str | None = None,
                                         status: str | None = None) -> list[dict]:
    """Semantic search over an agent's self-model by the vectorized REASONING account (read-only). ``query``
    is either raw text (embedded via ``embedder``) or a pre-built pgvector-text string. Returns rows with a
    cosine ``similarity`` in [0,1], most-similar first — the substrate for step-3b semantic corroboration
    ('does this same account already exist under a different label?') and, later (gated), Phase-2 decision-
    time retrieval ('am I about to do the thing I noted I'm bad at?'). ``exclude`` skips one (kind, subject)
    (e.g. the row being written); ``kind`` restricts to that observation kind. Fail-open → []."""
    qvec = query if (isinstance(query, str) and query.startswith("[")) else _embed(embedder, query or "")
    if not qvec:
        return []
    ex_kind, ex_subject = (exclude or (None, None))
    args = [owner_agent, qvec, max(1, limit), ex_kind or "", ex_subject or ""]
    clauses = ""
    if kind:                                            # dynamic placeholder numbering for the optionals
        args.append(kind)
        clauses += f" AND o.kind = ${len(args)}"
    if status:
        args.append(status)
        clauses += f" AND o.status = ${len(args)}"
    try:
        await _ensure_table(pool)
        rows = await pool.fetch(
            "SELECT o.kind, o.subject, o.observation, o.reasoning, o.status, o.strength, o.evidence_count, "
            "       o.last_reinforced, "
            # 2.5b: report the graduation link ONLY while the linked procedure is ACTIVE — so a retired/
            # superseded procedure (abandon_skill/supersede_skill) neither surfaces as authoritative guidance
            # nor C2-retires the proposition (which would leave a silent gap); the hunch falls back to its rung.
            "       CASE WHEN p.status = 'active' THEN o.consolidated_procedure_id END AS consolidated_procedure_id, "
            "       1 - (o.reasoning_embedding <=> $2::vector) AS similarity "
            "FROM symbol_self_observations o "
            "LEFT JOIN symbol_procedures p ON p.id = o.consolidated_procedure_id "
            "WHERE o.owner_agent=$1 AND o.reasoning_embedding IS NOT NULL "
            "  AND NOT (o.kind = $4 AND o.subject = $5)" + clauses + " "
            "ORDER BY o.reasoning_embedding <=> $2::vector LIMIT $3",
            *args)
    except Exception as e:  # noqa: BLE001
        log.debug("find_similar_self_observations failed: %s", e)
        return []
    out = []
    for r in rows:
        sim = float(r["similarity"] or 0.0)
        if sim >= min_sim:
            out.append({"kind": r["kind"], "subject": r["subject"], "observation": r["observation"],
                        "reasoning": r["reasoning"], "status": r["status"],
                        "strength": float(r["strength"] or 0.0), "evidence_count": int(r["evidence_count"] or 0),
                        "last_reinforced": r["last_reinforced"],
                        "consolidated_procedure_id": r["consolidated_procedure_id"],   # 2.5b: C2 retire + surface
                        "similarity": round(sim, 4)})
    return out


async def _resolve_corroboration_target(pool, owner_agent: str, kind: str, subject: str, reasoning: str,
                                        embedder, *, exclude_keys: set, threshold: float) -> str | None:
    """Step 3b: return an EXISTING same-kind observation's subject whose reasoning-ACCOUNT is a near-
    duplicate of this draft's — so we corroborate it rather than spawn a near-dup under a new subject — or
    None to write under the draft's own subject. Guardrails:
      * EXACT wins: if a row already exists at this (kind, subject) it is reinforced directly (return None);
        we never redirect off an exact match onto a merely-similar one.
      * PRIOR-CYCLE only: any (kind, subject) in ``exclude_keys`` (the keys already written THIS reflection
        cycle) is skipped, so a single reflection can NEVER corroborate itself → premature integration.
      * SAME kind only + a HIGH threshold — prefer under-merge (a spurious merge collapses distinct
        self-beliefs, the worse failure).
    Read-only, fail-open → None (falls back to exact-or-new)."""
    if not reasoning:
        return None
    try:
        exact = await pool.fetchrow(
            "SELECT 1 FROM symbol_self_observations WHERE owner_agent=$1 AND kind=$2 AND subject=$3",
            owner_agent, kind, subject)
        if exact:
            return None
        hits = await find_similar_self_observations(
            pool, owner_agent, reasoning, embedder=embedder, kind=kind, limit=6, exclude=(kind, subject))
    except Exception as e:  # noqa: BLE001
        log.debug("corroboration resolve failed: %s", e)
        return None
    for h in hits:
        if (kind, h["subject"]) in exclude_keys:
            continue                                    # written this cycle — not a prior corroboration
        if h["similarity"] >= threshold:
            return h["subject"]
    return None


# ── Phase 2.1: Surface — decision-time retrieval → propositions + influence provenance ─────────────
async def surface_for_decision(pool, owner_agent: str, context, *, embedder=None, action_ref=None,
                               limit: int | None = None) -> list[dict]:
    """Phase 2.1 Surface (front half): retrieve the INTEGRATED self-observations most RELEVANT to the
    current decision context (by reasoning-account similarity), record each as a pending influence
    (rung=surface) — the loop's provenance — and return them as PROPOSITIONS for the host to inject into
    deliberation ('you've noted X here; test it, don't assume it'). Propositional, never imperative;
    top-K + a relevance floor (the compute budget). The influence is scored later by
    resolve_surface_influences in the reflection tick. Inert unless reflection_surface_enabled. The ledger
    write is fail-open and never blocks the turn → returns [] on any error. ``action_ref`` links the
    influence to this turn (the caller's turn/episode id)."""
    if not config.settings.reflection_surface_enabled:
        return []
    if not context or not str(context).strip():
        return []
    cap = int(limit if limit is not None else config.settings.reflection_surface_cap)
    floor = float(config.settings.reflection_surface_sim_floor)
    import asyncio
    try:
        await _ensure_table(pool)
        # Cheap pre-check: skip the (per-turn, hot-path) embed + vector search entirely when the agent has
        # NO integrated, vectorized self-observation to surface — the common early-days case (finding MED-2).
        has_any = await pool.fetchval(
            "SELECT 1 FROM symbol_self_observations WHERE owner_agent=$1 AND status='integrated' "
            "AND reasoning_embedding IS NOT NULL LIMIT 1", owner_agent)
        if not has_any:
            return []
        # Embed OFF the event loop (the embedder is synchronous) so a per-turn surface never stalls the loop
        # (finding HIGH-1); the whole call is also wrapped in a hard timeout by the host.
        qvec = await asyncio.to_thread(_embed, embedder, str(context)[:2000])
        if not qvec:
            return []
        hits = await find_similar_self_observations(          # integrated-only window (finding MED-3)
            pool, owner_agent, qvec, limit=max(1, cap) * 2, min_sim=floor, status="integrated")
    except Exception as e:  # noqa: BLE001
        log.debug("surface retrieve failed: %s", e)
        return []
    if action_ref is None:                              # give this turn a handle so influences aren't
        import uuid                                     # orphaned (NULL action_ref can't be grouped/resolved)
        action_ref = "surface:" + uuid.uuid4().hex
    out: list[dict] = []
    for h in hits:
        if len(out) >= cap:
            break
        if config.settings.reflection_consolidate_enabled and h.get("consolidated_procedure_id") is not None:
            continue                                        # 2.5b C2: graduated → its procedure speaks, not Surface
        conf, label = _live_confidence(h)
        out.append({"kind": h["kind"], "subject": h["subject"], "observation": h["observation"],
                    "confidence": conf, "confidence_label": label, "similarity": h.get("similarity")})
    for o in out:                                       # provenance — one pending influence per surfaced hunch
        try:
            await record_influence(pool, owner_agent, o["kind"], o["subject"],
                                   action_ref=action_ref, rung="surface", confidence=o["confidence"])
        except Exception as e:  # noqa: BLE001
            log.debug("surface influence record failed: %s", e)
    return out


async def modulate_for_decision(pool, owner_agent: str, context, *, embedder=None,
                                action_ref=None, exclude: set | None = None) -> list[dict]:
    """Phase 2.3 Modulate (front half): at decision time, find the MOST relevant INTEGRATED approach-bearing
    hunch (moderate+ confidence) that carries a pre-derived corrective_strategy, and return it as ONE
    concrete strategy PROPOSITION for the host to inject ('you've noted X; a concrete step that tends to
    help: Y'), recording a `modulate` influence for the spine to score. Unlike Surface's bare 'you've noted
    X', Modulate offers the bespoke corrective step derived off-path (2.3a) — still propositional, never
    imperative. ONE per turn (never a wall stacked on Surface). moderate+ only (tentative → Surface only).
    ``exclude``: (kind, subject) keys the caller has already spoken to via a STRONGER rung this turn (Guard
    2.4 supersedes Modulate for the same hunch and folds in its strategy — G4) so Modulate never
    double-injects the guarded hunch. Inert unless reflection_modulate_enabled; fail-open → []."""
    if not config.settings.reflection_modulate_enabled:
        return []
    if not context or not str(context).strip():
        return []
    floor = float(config.settings.reflection_surface_sim_floor)   # reuse Surface's relevance floor
    import asyncio
    try:
        await _ensure_table(pool)
        # Cheap pre-check: skip the per-turn embed + vector search when there is NO integrated approach-
        # bearing hunch WITH a derived strategy to offer (the common case until 2.3a has filled some in).
        has_any = await pool.fetchval(
            "SELECT 1 FROM symbol_self_observations WHERE owner_agent=$1 AND status='integrated' "
            "AND reasoning_embedding IS NOT NULL AND corrective_strategy IS NOT NULL "
            "AND kind = ANY($2::text[]) LIMIT 1", owner_agent, list(_FAILURE_KINDS))
        if not has_any:
            return []
        qvec = await asyncio.to_thread(_embed, embedder, str(context)[:2000])   # embed OFF the event loop
        if not qvec:
            return []
        hits = await find_similar_self_observations(
            pool, owner_agent, qvec, limit=8, min_sim=floor, status="integrated")
    except Exception as e:  # noqa: BLE001
        log.debug("modulate retrieve failed: %s", e)
        return []
    chosen = None
    exclude = {_norm_key(k, s) for (k, s) in (exclude or set())}   # normalize both sides for the match
    for h in hits:                                       # top relevant approach-bearing, moderate+, with a strategy
        if h["kind"] not in _FAILURE_KINDS:
            continue
        if config.settings.reflection_consolidate_enabled and h.get("consolidated_procedure_id") is not None:
            continue                                        # 2.5b C2: graduated → its DURABLE procedure speaks
        if _norm_key(h["kind"], h["subject"]) in exclude:   # a stronger rung (Guard) already spoke to it (G4)
            continue
        conf, label = _live_confidence(h)
        if label == "tentative":                         # Modulate needs moderate+ (design: moderately held+)
            continue
        try:
            strat = await pool.fetchval(
                "SELECT corrective_strategy FROM symbol_self_observations "
                "WHERE owner_agent=$1 AND kind=$2 AND subject=$3", owner_agent, h["kind"], h["subject"])
        except Exception as e:  # noqa: BLE001
            log.debug("modulate strategy fetch failed: %s", e)
            return []
        if not strat:
            continue
        # Curated plasticity — efficacy gate (docs/integrated-agency-plasticity-design.md §7): skip a
        # corrective step whose OPERATIONAL efficacy has proven persistently HURT ("failed N times"), so
        # Modulate stops offering a step that keeps making things worse. Reads the DURABLE rollup and does
        # NOT mutate it — the 2.5 Consolidation gate still sees the true efficacy history (an accurate-but-
        # inefficacious hunch stays un-consolidated, as intended). Flag-gated → NO extra query + no
        # behaviour change when off (byte-identical).
        if config.settings.reflection_modulate_efficacy_gate_enabled:
            try:
                eff = await pool.fetchrow(
                    "SELECT corrective_efficacy_trials AS trials, corrective_efficacy_score AS score "
                    "FROM symbol_self_observations WHERE owner_agent=$1 AND kind=$2 AND subject=$3",
                    owner_agent, h["kind"], h["subject"])
            except Exception:  # noqa: BLE001 — efficacy read must never break decision-time injection
                eff = None
            if (eff and (eff["trials"] or 0) >= config.settings.reflection_modulate_efficacy_min_trials
                    and (eff["score"] or 0.0) <= config.settings.reflection_modulate_efficacy_floor):
                log.debug("modulate: skip persistently-hurt strategy (%s,%s) score=%s trials=%s",
                          h["kind"], h["subject"], eff["score"], eff["trials"])
                continue
        chosen = {"kind": h["kind"], "subject": h["subject"], "observation": h["observation"],
                  "confidence": conf, "confidence_label": label, "strategy": strat,
                  "similarity": h.get("similarity")}
        break
    if chosen is None:
        return []
    if action_ref is None:
        import uuid
        action_ref = "modulate:" + uuid.uuid4().hex
    try:
        await record_influence(pool, owner_agent, chosen["kind"], chosen["subject"],
                               action_ref=action_ref, rung="modulate", confidence=chosen["confidence"],
                               strategy=chosen.get("strategy"))     # Modulate always carries a step
    except Exception as e:  # noqa: BLE001
        log.debug("modulate influence record failed: %s", e)
    return [chosen]


async def guard_for_decision(pool, owner_agent: str, context, *, embedder=None,
                             action_ref=None) -> list[dict]:
    """Phase 2.4 Guard (front half) — the top of the propositional ladder, a GATE not a wall.
    At decision time, when a WELL-ESTABLISHED failure-kind hunch (confidence >= 0.7, the top band) is
    relevant to the turn, return ONE HIGH-FRICTION proposition for the host to inject — 'you've failed this
    way before (pattern X, well-established); pause & verify before proceeding, and if you go ahead, state
    why' — CARRYING the hunch's pre-derived corrective_strategy when it has one (G4: Guard =
    *whether* to act, Modulate = *how*, fused into ONE voice so there's no double-friction). Records a
    `guard` influence; the resolver scores it for ACCURACY like any rung — and that is where G3
    'quiet-it' falls out for FREE: a reasoned bypass that succeeds reads as 'the failure did NOT recur this
    time' → refute → the hunch's strength drops out of the well-established band → the Guard stops firing (it
    adapts to the agent's growing competence). Never imperative — it can always proceed; the stated reason is
    captured as evidence. ONE per turn; SUPERSEDES Modulate for the same hunch (the host passes this hunch's
    key to modulate_for_decision's ``exclude``). Inert unless reflection_guard_enabled; fail-open → []."""
    if not config.settings.reflection_guard_enabled:
        return []
    if not context or not str(context).strip():
        return []
    floor = float(config.settings.reflection_surface_sim_floor)   # reuse Surface's relevance floor
    import asyncio
    try:
        await _ensure_table(pool)
        # Cheap pre-check: skip the per-turn embed + vector search when there is NO integrated FAILURE-kind
        # hunch at all (the well-established band is applied per-hit below — the SQL can't cheaply compute the
        # corroboration-blended label, and a strategy is OPTIONAL for Guard, unlike Modulate).
        has_any = await pool.fetchval(
            "SELECT 1 FROM symbol_self_observations WHERE owner_agent=$1 AND status='integrated' "
            "AND reasoning_embedding IS NOT NULL AND kind = ANY($2::text[]) LIMIT 1",
            owner_agent, list(_FAILURE_KINDS))
        if not has_any:
            return []
        qvec = await asyncio.to_thread(_embed, embedder, str(context)[:2000])   # embed OFF the event loop
        if not qvec:
            return []
        hits = await find_similar_self_observations(
            pool, owner_agent, qvec, limit=8, min_sim=floor, status="integrated")
    except Exception as e:  # noqa: BLE001
        log.debug("guard retrieve failed: %s", e)
        return []
    chosen = None
    for h in hits:                                       # top relevant WELL-ESTABLISHED failure-kind hunch
        if h["kind"] not in _FAILURE_KINDS:              # Guard gates only on FAILURE-derived patterns
            continue
        if config.settings.reflection_consolidate_enabled and h.get("consolidated_procedure_id") is not None:
            continue                                        # 2.5b C2: graduated → its procedure speaks, not Guard
        conf, label = _live_confidence(h)
        if label != "well-established":                  # Guard needs the TOP band (>= 0.7); weaker → Modulate
            continue
        strat = None                                     # a strategy is a BONUS (G4), not a requirement
        eff_trials, eff_score = 0, 0.0                    # 2.7: efficacy sign gates elevation to an operating RULE
        try:
            row = await pool.fetchrow(
                "SELECT corrective_strategy AS strategy, corrective_efficacy_trials AS trials, "
                "corrective_efficacy_score AS score FROM symbol_self_observations "
                "WHERE owner_agent=$1 AND kind=$2 AND subject=$3", owner_agent, h["kind"], h["subject"])
            strat = row["strategy"] if row else None
            if row:
                eff_trials, eff_score = int(row["trials"] or 0), float(row["score"] or 0.0)
            # Curated plasticity — efficacy gate PARITY with Modulate (see modulate_for_decision above).
            # Guard fires on the TOP band and SUPERSEDES Modulate for the hunch (the host passes Guard's key
            # to modulate's ``exclude``), so a persistently-hurt step attached to a well-established hunch would
            # otherwise BYPASS the Modulate gate entirely. Drop just the STEP — Guard still gates STEPLESS (its
            # 'you've failed this way before, pause & verify' value is independent of the how, and keeps adapting
            # via refutation). Does NOT mutate the efficacy rollup (Consolidation still sees true history).
            # Same flag + thresholds as Modulate; flag-gated → byte-identical when off.
            if (strat and config.settings.reflection_modulate_efficacy_gate_enabled
                    and (row["trials"] or 0) >= config.settings.reflection_modulate_efficacy_min_trials
                    and (row["score"] or 0.0) <= config.settings.reflection_modulate_efficacy_floor):
                log.debug("guard: drop persistently-hurt step (%s,%s) score=%s trials=%s; gate stays stepless",
                          h["kind"], h["subject"], row["score"], row["trials"])
                strat = None
        except Exception as e:  # noqa: BLE001
            log.debug("guard strategy fetch failed: %s", e)     # non-fatal — gate still fires without a step
        chosen = {"kind": h["kind"], "subject": h["subject"], "observation": h["observation"],
                  "confidence": conf, "confidence_label": label, "strategy": strat,
                  "efficacy_trials": eff_trials, "efficacy_score": eff_score,
                  "similarity": h.get("similarity")}
        break
    if chosen is None:
        return []
    if action_ref is None:
        import uuid
        action_ref = "guard:" + uuid.uuid4().hex
    try:
        await record_influence(pool, owner_agent, chosen["kind"], chosen["subject"],
                               action_ref=action_ref, rung="guard", confidence=chosen["confidence"],
                               strategy=chosen.get("strategy"))    # may be None — Guard can gate stepless
    except Exception as e:  # noqa: BLE001
        log.debug("guard influence record failed: %s", e)
    return [chosen]


# ── Phase 2.5b: surface the GRADUATED procedure — "put the learning into practice" ─────────────────
async def consolidated_steps_for_decision(pool, owner_agent: str, context, *, embedder=None,
                                          limit: int | None = None) -> list[dict]:
    """Phase 2.5b: at decision time, surface the DURABLE learned procedure(s) for hunch(es) relevant to the
    turn that have GRADUATED (consolidated_procedure_id set) — the single AUTHORITATIVE 'you've learned this
    works here: <action>' that supersedes the provisional Surface/Modulate/Guard proposition (the C2 single
    voice; the rungs skip a consolidated hunch when this is active). Reads the linked symbol_procedure's
    action. Read-only — the procedure's OWN success/trial counters (plasticity) carry its efficacy, so no
    influence is recorded here (that, + the C3 de-consolidation monitor, is slice 2). Inert unless
    reflection_consolidate_enabled; top-K + the same relevance floor the rungs use; fail-open → []."""
    if not config.settings.reflection_consolidate_enabled:
        return []
    if not context or not str(context).strip():
        return []
    cap = int(limit if limit is not None else 1)
    floor = float(config.settings.reflection_surface_sim_floor)
    import asyncio
    try:
        await _ensure_table(pool)
        # Cheap pre-check: skip the per-turn embed + vector search when NO hunch has graduated yet.
        has_any = await pool.fetchval(
            "SELECT 1 FROM symbol_self_observations WHERE owner_agent=$1 AND status='integrated' "
            "AND reasoning_embedding IS NOT NULL AND consolidated_procedure_id IS NOT NULL LIMIT 1", owner_agent)
        if not has_any:
            return []
        qvec = await asyncio.to_thread(_embed, embedder, str(context)[:2000])   # embed OFF the event loop
        if not qvec:
            return []
        hits = await find_similar_self_observations(
            pool, owner_agent, qvec, limit=8, min_sim=floor, status="integrated")
    except Exception as e:  # noqa: BLE001
        log.debug("consolidated steps retrieve failed: %s", e)
        return []
    out: list[dict] = []
    for h in hits:
        if len(out) >= cap:
            break
        pid = h.get("consolidated_procedure_id")
        if pid is None:
            continue
        try:
            prow = await pool.fetchrow(                   # status='active' = defence-in-depth (find_similar
                "SELECT expected_outcome, description FROM symbol_procedures "   # already nulls a retired link)
                "WHERE id=$1 AND status='active'", int(pid))
        except Exception as e:  # noqa: BLE001
            log.debug("consolidated procedure fetch failed: %s", e)
            continue
        action = (prow["expected_outcome"] or prow["description"] if prow else "") or ""
        action = action.strip()
        if not action:                                   # a procedure with no usable action can't carry the default
            continue
        out.append({"kind": h["kind"], "subject": h["subject"], "observation": h["observation"],
                    "action": action, "procedure_id": int(pid), "similarity": h.get("similarity")})
    return out


# ── Phase 2.4b: the verification-availability gate — the hunch-independent 'dark room' (G1) ──
_THRASH_MARKER = "repeated attempts made no progress"   # the phrase UNIQUE to thrash reasons — the Unknown
                                                        # Unknown; auth/capability 'walls' never carry it.


def _thrash_task(reason: str) -> str:
    """The TASK portion of a thrash verification_reason (the topic the agent is stuck on), stripped of the constant
    'Blocked… thrash:' / '. What would unblock it…' boilerplate so topic-matching sees the task, not the frame."""
    r = reason or ""
    if "thrash:" in r:
        r = r.split("thrash:", 1)[1]
    return r.split(". What would unblock", 1)[0].strip()


def _cosine(a, b) -> float:
    """Cosine similarity of two equal-length vectors. 0.0 on any degenerate input."""
    if not a or not b or len(a) != len(b):
        return 0.0
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if na and nb else 0.0


def _embed_raw(embedder, text: str):
    """Embed to a RAW float list (for in-process cosine), not the pgvector-text string ``_embed`` returns for
    binding. Fail-open → None."""
    if embedder is None or not text:
        return None
    try:
        vec = embedder.embed(text)
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)
    except Exception as e:  # noqa: BLE001
        log.debug("raw embed failed: %s", e)
        return None


async def _recent_thrash(pool, owner_agent: str, window: int,
                         *, isolated: bool = False) -> tuple[int, int, list]:
    """Recent THRASH episodes (the 'dark room' — no-progress-no-clear-reason) over the last ``window``
    episodes: returns (thrash_count, total_count, task_list) — the DISTINCT recent thrash TASK texts, each
    individually bounded (so a burst of unrelated long tasks can't truncate a still-in-window repeated topic
    out of the match — the review's P2; matched one-by-one, not as a truncated concatenation). The phrase
    ``_THRASH_MARKER`` appears ONLY on thrash reasons, so auth/capability 'walls' (verified, actionable — a
    Known Unknown) are naturally EXCLUDED (H1). The task text lets the caller check whether THIS turn is about
    what's been thrashing (scoped, not just 'some failure hunch is relevant'). OWNERSHIP: an isolated agent's
    episodes may be owner-stamped OR NULL-owned (postmortem_mode='off' writes NULL) — sometimes MIXED — so for
    ``isolated`` we read owner-OR-NULL in ONE ordered window (a stale owner-stamped row must not hide newer
    NULL-owned outcomes — the review's P2). On a SHARED graph we read STRICTLY the owner (never another
    agent's episodes); if that DB writes NULL-owned episodes the gate is intentionally inert there (safe, not
    operational — enabling it on a shared graph additionally needs postmortem owner-stamping). Read-only,
    fail-open → (0,0,'')."""
    try:
        if isolated:                                    # single-tenant: owner-stamped AND NULL-owned are this agent's
            rows = await pool.fetch(
                "SELECT verification_reason FROM symbol_episodes "
                "WHERE owner_agent = $1 OR owner_agent IS NULL ORDER BY created_at DESC LIMIT $2",
                owner_agent, int(window))
        else:                                           # shared graph: STRICTLY this owner (no cross-agent read)
            rows = await pool.fetch(
                "SELECT verification_reason FROM symbol_episodes WHERE owner_agent = $1 "
                "ORDER BY created_at DESC LIMIT $2", owner_agent, int(window))
        total = len(rows)
        thrash_reasons = [r["verification_reason"] for r in rows
                          if _THRASH_MARKER in (r["verification_reason"] or "").lower()]
        tasks: list = []                                # DISTINCT tasks, most-recent-first, each bounded
        seen: set = set()
        for r in thrash_reasons:
            t = _thrash_task(r)[:300]
            if t and t not in seen:
                seen.add(t)
                tasks.append(t)
            if len(tasks) >= 8:                         # bound the per-task embeds (topics, not repeats)
                break
        return len(thrash_reasons), total, tasks
    except Exception as e:  # noqa: BLE001
        log.debug("recent thrash count failed: %s", e)
        return 0, 0, []


async def thrash_gate_for_decision(pool, owner_agent: str, context, *, embedder=None,
                                   action_ref=None, isolated: bool = False) -> list[dict]:
    """Phase 2.4b Guard (G1) — the hunch-INDEPENDENT verification-availability gate. When recent
    episodes show a run of THRASH (the 'dark room': no progress, no clear reason — distinct from an
    auth/capability 'wall', which is a verified, actionable Known Unknown), return ONE high-friction gate
    PROPOSITION for the host ('you've been going in circles here with no way to confirm progress — pause; a
    read-only check, or a different move?'). Fires SCOPED (a failure-kind hunch is relevant to THIS turn = you
    are re-entering the SAME dark room) or GLOBAL (thrash density over a threshold = 'dizzy', regardless of
    topic). H3(b): attributes a `guard` influence to that failure hunch so the live thrash becomes evidence
    that STRENGTHENS the learned belief — over ticks it crosses the well-established band and the 2.4a
    hunch-gate takes over (reactive circuit-breaker → proactive governor). Never imperative; the host runs
    2.4a FIRST (one guard voice/turn). Inert unless reflection_guard_thrash_enabled; fail-open → []."""
    if not config.settings.reflection_guard_thrash_enabled:
        return []
    if not context or not str(context).strip():
        return []
    window = int(config.settings.reflection_guard_thrash_window)
    thrash_n, total_n, thrash_tasks = await _recent_thrash(pool, owner_agent, window, isolated=isolated)
    if thrash_n < int(config.settings.reflection_guard_thrash_min):   # not enough dark-room signal to arm
        return []
    density = (thrash_n / total_n) if total_n else 0.0
    glob = density >= float(config.settings.reflection_guard_thrash_global_ratio)   # 'dizzy' — topic-agnostic
    floor = float(config.settings.reflection_surface_sim_floor)
    import asyncio
    # SCOPED (the primary trigger): is THIS turn about what the agent has been THRASHING on? Compare the current
    # context to EACH distinct recent thrash task (individually, so an unrelated burst can't hide a relevant
    # repeated topic — the review's P2) and take the max. Genuinely ties the trigger to the thrashing episodes
    # (not merely 'some failure hunch is relevant to the turn'). Embeds OFF the event loop.
    qraw = await asyncio.to_thread(_embed_raw, embedder, str(context)[:2000])
    topic_match = False
    if qraw:
        for _task in thrash_tasks:
            traw = await asyncio.to_thread(_embed_raw, embedder, _task)
            if traw and _cosine(qraw, traw) >= floor:
                topic_match = True
                break
    if not (topic_match or glob):                       # armed, but neither trigger met → stay silent
        return []
    out = {"trigger": "scoped" if topic_match else "global", "thrash_n": thrash_n, "total_n": total_n,
           "density": round(density, 3)}
    # ATTRIBUTION (H3b) ONLY on a SCOPED trigger: the live thrash is evidence for a failure hunch relevant to
    # THIS (thrash-matched) topic. A GLOBAL 'dizzy' trigger fires the warning REACTIVELY with NO attribution —
    # attaching an unrelated belief by strength would misattribute + corrupt scoring (the review's P2b; and
    # the documented H3 decision to skip attribution when nothing is close enough).
    if topic_match:
        chosen = None
        try:
            await _ensure_table(pool)
            if qraw:                                    # reuse the context embedding (json form) for retrieval
                hits = await find_similar_self_observations(
                    pool, owner_agent, json.dumps(qraw), limit=8, min_sim=floor)
                chosen = next((h for h in hits if h["kind"] in _FAILURE_KINDS), None)
        except Exception as e:  # noqa: BLE001
            log.debug("thrash gate retrieve failed: %s", e)
        if chosen is not None:                          # H3(b): the live thrash is EVIDENCE for this hunch
            conf, _label = _live_confidence(chosen)
            strat = None
            try:
                row = await pool.fetchrow(
                    "SELECT corrective_strategy AS strategy, corrective_efficacy_trials AS trials, "
                    "corrective_efficacy_score AS score FROM symbol_self_observations "
                    "WHERE owner_agent=$1 AND kind=$2 AND subject=$3",
                    owner_agent, chosen["kind"], chosen["subject"])
                strat = row["strategy"] if row else None
                # Curated plasticity — efficacy gate PARITY (see guard_for_decision / modulate_for_decision):
                # the thrash gate (2.4b) carries the SAME corrective step as Guard, so a persistently-hurt step
                # must be dropped here too — otherwise it bypasses the gate on the dark-room path (this is the
                # THIRD strategy-carrying producer; Surface/Probe carry no step). Drop the STEP; the dark-room
                # 'you're going in circles — pause' warning still fires STEPLESS. No rollup mutation; flag-gated.
                if (strat and config.settings.reflection_modulate_efficacy_gate_enabled
                        and (row["trials"] or 0) >= config.settings.reflection_modulate_efficacy_min_trials
                        and (row["score"] or 0.0) <= config.settings.reflection_modulate_efficacy_floor):
                    log.debug("thrash gate: drop persistently-hurt step (%s,%s) score=%s trials=%s; gate stays stepless",
                              chosen["kind"], chosen["subject"], row["score"], row["trials"])
                    strat = None
            except Exception as e:  # noqa: BLE001
                log.debug("thrash gate strategy fetch failed: %s", e)
            if action_ref is None:
                import uuid
                action_ref = "thrash:" + uuid.uuid4().hex
            try:
                await record_influence(pool, owner_agent, chosen["kind"], chosen["subject"],
                                       action_ref=action_ref, rung="guard", confidence=conf, strategy=strat)
            except Exception as e:  # noqa: BLE001
                log.debug("thrash gate influence record failed: %s", e)
            out.update(kind=chosen["kind"], subject=chosen["subject"],
                       observation=chosen.get("observation"), strategy=strat)
    return [out]


# ── Phase 2.0: the learning spine — acting on a hunch scores the hunch ─────────────────────────────
async def _compute_action_outcome(pool, owner_agent: str, kind: str, subject: str, *, confirmed: bool,
                                  weight: float = 1.0, refute_reason: str | None = None) -> dict | None:
    """COMPUTE (no write) the belief update a confirm/refute outcome WOULD make to a self-observation.
    CONFIRMED → EWMA up with an action-weighted alpha (acting-and-being-right is stronger evidence than
    re-observing) + one corroboration; REFUTED → multiplicative strength decrement. The Falsification
    Vector (2.2b): a ``refute_reason`` of 'data_drift' (the hunch WAS accurate, the world moved) applies the
    GENTLER decrement — a slow lapse, not a punishment for correct reasoning; 'epistemic_gap' (sound
    reasoning, sparse data) the MEDIUM decrement; 'logic_error' (or unspecified) the FULL decrement. A refute
    can drop a well-established hunch below the integrate threshold → de-integrate. Computed from the
    decayed-to-now prior. The WRITE is the CALLER's job, applied ATOMICALLY with the ledger mark (so a
    failure can't leave the belief moved but the influence still pending — a double-count on retry).
    Return contract: {delta, strength, status, evidence_count} → the target values to write; {missing:True}
    → the hunch row is gone (resolve the ledger, no belief write); None → a TRANSIENT fetch error (leave the
    influence pending, retryable)."""
    kind, subject = _norm_key(kind, subject)
    tau_s = float(config.settings.reflection_decay_tau_s)
    thresh = float(config.settings.reflection_integrate_threshold)
    w = max(0.0, min(1.0, float(weight)))
    now = time.time()
    try:
        await _ensure_table(pool)
        row = await pool.fetchrow(
            "SELECT strength, evidence_count, last_reinforced FROM symbol_self_observations "
            "WHERE owner_agent=$1 AND kind=$2 AND subject=$3", owner_agent, kind, subject)
    except Exception as e:  # noqa: BLE001
        log.debug("action-outcome fetch failed (transient): %s", e)
        return None
    if row is None:
        return {"missing": True}
    prior = _decayed(float(row["strength"] or 0.0), row["last_reinforced"], now, tau_s)
    count = int(row["evidence_count"] or 0)
    if confirmed:
        alpha = min(0.9, float(config.settings.reflection_evidence_alpha)
                    * float(config.settings.reflection_action_evidence_bonus)) * w
        new = prior + alpha * (1.0 - prior)
        if new > prior:                                 # a confirm that didn't move strength (w≈0) is not
            count += 1                                  # a corroboration — don't inflate the ≥2 gate (LOW-2)
    else:
        # Falsification Vector: data_drift lapses gently (right hunch, world moved); epistemic_gap is
        # medium (sound reasoning, sparse data — don't punish the system's blindness as a logic fault);
        # logic_error (default) takes the full decrement (flawed inference).
        if refute_reason == "data_drift":
            decr = float(config.settings.reflection_refute_datadrift_decrement)
        elif refute_reason == "epistemic_gap":
            decr = float(config.settings.reflection_refute_epistemic_gap_decrement)
        else:
            decr = float(config.settings.reflection_refute_decrement)
        new = prior * (1.0 - decr * w)
    new = max(0.0, min(1.0, new))
    status = "integrated" if (new >= thresh and count >= 2) else "forming"
    # last_reinforced (written by the caller) will be now on BOTH confirm and refute: `new` is computed
    # as-of-now (prior decayed to now first), so the stored value MUST carry now as its anchor or the next
    # read would decay it a second time over the already-elapsed span.
    return {"delta": round(new - prior, 4), "strength": round(new, 4),
            "status": status, "evidence_count": count}


async def record_influence(pool, owner_agent: str, kind: str, subject: str, *, action_ref=None,
                           rung: str, confidence: float | None = None,
                           strategy: str | None = None) -> int | None:
    """Log that a self-observation INFLUENCED an action (Phase 2.0 provenance) — the front half of the
    loop. Returns the influence id (resolve it later with the outcome), or None. ``strategy`` (2.4a): the
    corrective step ACTUALLY injected at this decision (Modulate always has one; Guard may fire without) —
    recorded on the row so efficacy scores what was SHOWN, not the observation's later-changed strategy, and
    a strategyless injection is never credited a phantom step. Always records (the ledger is observability
    even in shadow mode). Fail-open."""
    kind, subject = _norm_key(kind, subject)
    rung = (rung or "").strip().lower()
    if kind not in _VALID_KINDS or not subject or rung not in _VALID_RUNGS:
        return None
    now = time.time()
    try:
        await _ensure_table(pool)
        rid = await pool.fetchval(
            "INSERT INTO symbol_self_observation_influences"
            " (owner_agent, obs_kind, obs_subject, action_ref, rung, confidence_at_decision,"
            "  injected_strategy, created_at)"
            " VALUES ($1,$2,$3,$4,$5,$6,$7,$8)"
            # a repeat for the same (hunch, action) upserts the SAME row (dedup) — never a 2nd that would
            # double-count one action's outcome; a still-pending row stays pending (cause untouched).
            " ON CONFLICT (owner_agent, obs_kind, obs_subject, action_ref) DO UPDATE SET"
            "  rung = EXCLUDED.rung, confidence_at_decision = EXCLUDED.confidence_at_decision,"
            "  injected_strategy = EXCLUDED.injected_strategy"
            " RETURNING id",
            owner_agent, kind, subject, (str(action_ref) if action_ref is not None else None),
            rung, (float(confidence) if confidence is not None else None),
            (str(strategy) if strategy else None), now)
        return int(rid) if rid is not None else None
    except Exception as e:  # noqa: BLE001
        log.debug("record_influence failed: %s", e)
        return None


async def resolve_influence(pool, influence_id: int, cause: str, *, weight: float = 1.0,
                            score: bool = True, refute_reason: str | None = None) -> dict | None:
    """Resolve a pending influence with the outcome CAUSE (Phase 2.0) — the back half of the loop.
    ``cause``: 'confirmed' | 'refuted' (score the hunch) | 'abstain'. ABSTAIN is the survivor-bias
    guard: an execution failure UNRELATED to the hunch's claim (a 404/timeout/transient error) — the claim
    was never tested, so NOTHING is applied and the hunch is not punished. ``score=False`` resolves the
    ledger row (provenance) WITHOUT applying the strength delta — used when ONE judgment about a hunch
    resolves several of its influences (surfaced across turns), so the hunch is scored at most once. The
    strength change is applied only when reflection_learning_enabled (else shadow), and — when it IS applied
    — the belief-write and the ledger-mark commit ATOMICALLY (one data-modifying statement), so a failure
    can never leave the belief moved with the influence still pending (which a retry would then re-score).
    Idempotent (a resolved id is skipped). Fail-open → None."""
    cause = (cause or "").strip().lower()
    if cause not in _VALID_CAUSES:
        return None
    now = time.time()
    try:
        await _ensure_table(pool)
        inf = await pool.fetchrow(
            "SELECT owner_agent, obs_kind, obs_subject FROM symbol_self_observation_influences "
            "WHERE id=$1 AND cause IS NULL", int(influence_id))
    except Exception as e:  # noqa: BLE001
        log.debug("resolve_influence load failed: %s", e)
        return None
    if inf is None:
        return None                                     # unknown or already resolved
    owner = inf["owner_agent"]
    kind, subject = _norm_key(inf["obs_kind"], inf["obs_subject"])
    delta = None
    scored = None
    if cause in ("confirmed", "refuted") and score:     # abstain / sibling apply nothing (claim untested)
        scored = await _compute_action_outcome(
            pool, owner, kind, subject, confirmed=(cause == "confirmed"), weight=weight,
            refute_reason=(refute_reason if cause == "refuted" else None))
        if scored is None:
            # TRANSIENT fetch failure — do NOT consume the idempotency token; leave the influence pending
            # so the outcome can be re-attributed later, rather than silently losing the evidence (MED-1).
            return None
        if not scored.get("missing"):
            delta = scored["delta"]
    apply_belief = (scored is not None and not scored.get("missing")
                    and bool(config.settings.reflection_learning_enabled))
    try:
        if apply_belief:
            # ATOMIC + CLAIM-FIRST belief-write + ledger-mark in ONE data-modifying statement. The influence
            # is CLAIMED conditionally (`cause IS NULL`) in the leading CTE, and the belief write only fires
            # when that claim succeeded (`EXISTS (SELECT 1 FROM claim)`). So: (1) both land or NEITHER — a
            # failure returns None, the influence stays pending, cleanly retryable (closes the belief-moved-
            # but-ledger-pending window; the review HIGH); and (2) two concurrent resolvers can't both score —
            # only the one that wins the `cause IS NULL` claim moves the belief (the review's concurrent
            # double-score P1). Shields the Surface rung too (it re-fetches pending influences with no
            # external idempotency token, unlike Probe's executed-proposal).
            await pool.execute(
                "WITH claim AS ("
                " UPDATE symbol_self_observation_influences SET cause=$1, delta=$2, applied=true,"
                " resolved_at=$3 WHERE id=$4 AND cause IS NULL RETURNING 1) "
                "UPDATE symbol_self_observations SET strength=$5, evidence_count=$6, status=$7,"
                " last_reinforced=$8 WHERE owner_agent=$9 AND kind=$10 AND subject=$11"
                " AND EXISTS (SELECT 1 FROM claim)",
                cause, delta, now, int(influence_id),
                scored["strength"], scored["evidence_count"], scored["status"], now,
                owner, kind, subject)
        else:
            # Shadow (learning off) / abstain / provenance-only sibling / pruned hunch: mark the ledger
            # ONLY — no belief moves. `cause IS NULL` claim guard so a concurrent resolver can't re-mark.
            await pool.execute(
                "UPDATE symbol_self_observation_influences SET cause=$2, delta=$3, applied=$4, "
                "resolved_at=$5 WHERE id=$1 AND cause IS NULL", int(influence_id), cause, delta, False, now)
    except Exception as e:  # noqa: BLE001
        log.debug("resolve_influence write failed: %s", e)
        return None
    return {"cause": cause, "delta": delta, "applied": bool(apply_belief), "scored": scored}


async def record_efficacy(pool, influence_id: int, efficacy: str, *, reason: str | None = None,
                          count_trial: bool = True) -> bool:
    """Modulate 2.3c: stamp the OPERATIONAL-UTILITY verdict on a strategy-bearing influence
    (`modulate` or `guard` — Guard carries the Modulate step, G4) — did applying the corrective strategy
    actually help? This NEVER touches the hunch's strength (that is
    ACCURACY, resolved separately). ``efficacy`` ∈ _VALID_EFFICACY (helped|neutral|hurt|inconclusive|
    not_applied|untested). When ``count_trial`` and the verdict is a real trial (only helped/neutral/hurt —
    inconclusive/not_applied/untested are non-counting, see _EFFICACY_TRIAL), the strategy's durable rollup on
    the observation is incremented (trials+1; score += +1/0/-1) — survives the ledger prune, feeds 2.5 Consolidation.
    ``count_trial=False`` records the verdict for provenance on a SIBLING influence of an already-counted
    hunch (one strategy trial per hunch per resolver pass — mirrors accuracy's score-once dedup), so repeated
    injections of the same strategy in one window don't inflate the track record.
    Claim-first + idempotent: the `efficacy IS NULL` guard means only ONE writer stamps (and bumps) a row —
    concurrency- and retry-safe, atomic with the rollup (both land or neither). Fail-open → False."""
    efficacy = (efficacy or "").strip().lower()
    if efficacy not in _VALID_EFFICACY:
        return False
    bump = count_trial and efficacy in _EFFICACY_TRIAL
    now = time.time()
    try:
        await _ensure_table(pool)
        # CLAIM the ledger row (modulate + not-yet-stamped) and, IN THE SAME statement, bump the observation's
        # durable efficacy rollup — but only if the claim won (`FROM claim`), so a retry/concurrent pass can't
        # double-count. `trials`/`score` deltas are 0 for untested or a provenance sibling → efficacy stamped,
        # rollup untouched.
        res = await pool.execute(
            "WITH claim AS ("
            " UPDATE symbol_self_observation_influences SET efficacy=$2, efficacy_reason=$3, efficacy_at=$4"
            " WHERE id=$1 AND rung IN ('modulate','guard') AND efficacy IS NULL"
            " RETURNING owner_agent, obs_kind, obs_subject) "
            "UPDATE symbol_self_observations o "
            " SET corrective_efficacy_trials = o.corrective_efficacy_trials + $5,"
            "     corrective_efficacy_score = o.corrective_efficacy_score + $6,"
            # 2.9 enforcement: the consecutive-ignore streak — only on the COUNTED pass ($7), so sibling
            # provenance influences of the same hunch don't multiply it. not_applied → +1; any ENGAGED
            # verdict (helped/neutral/hurt/inconclusive) → reset to 0; untested (unknown) → unchanged.
            "     corrective_not_applied_streak = CASE"
            "        WHEN $7 = false THEN o.corrective_not_applied_streak"
            "        WHEN $2 = 'not_applied' THEN o.corrective_not_applied_streak + 1"
            "        WHEN $2 IN ('helped','neutral','hurt','inconclusive') THEN 0"
            "        ELSE o.corrective_not_applied_streak END "
            "FROM claim "
            "WHERE o.owner_agent = claim.owner_agent AND o.kind = claim.obs_kind"
            " AND o.subject = claim.obs_subject",
            int(influence_id), efficacy, (str(reason)[:400] if reason else None), now,
            (1 if bump else 0), (_EFFICACY_TRIAL.get(efficacy, 0.0) if bump else 0.0),
            bool(count_trial))
        # The trailing UPDATE reports rows matched; when the hunch row exists AND the claim won it is "UPDATE 1".
        # A won claim on a hunch with a 0/0 bump (untested/sibling) is still "UPDATE 1" (deltas add 0). A LOST
        # claim (already stamped) touches nothing → "UPDATE 0". Treat any non-zero as stamped.
        return isinstance(res, str) and res.rsplit(" ", 1)[-1].isdigit() and int(res.rsplit(" ", 1)[-1]) > 0
    except Exception as e:  # noqa: BLE001
        log.debug("record_efficacy failed: %s", e)
        return False


async def corrective_efficacy(pool, owner_agent: str, kind: str, subject: str) -> dict:
    """Read a corrective strategy's operational-utility track record (2.3c) for a hunch: trials, the summed
    score (+1 helped / 0 neutral / -1 hurt), and the derived rate ∈ [-1, 1]. The 2.5 Consolidation gate reads
    this alongside accuracy (a hunch consolidates only when BOTH accurate AND efficacious). The rate is a
    COARSE operational signal — the per-trial verdict is an LLM read of a rolling digest, so the gate MUST
    require a MINIMUM number of trials (not graduate on one 'helped') and treat a stale-attribution risk as
    reason to demand more evidence, not less. Read-only, fail-open → zeros."""
    kind, subject = _norm_key(kind, subject)
    try:
        await _ensure_table(pool)
        row = await pool.fetchrow(
            "SELECT corrective_efficacy_trials AS trials, corrective_efficacy_score AS score "
            "FROM symbol_self_observations WHERE owner_agent=$1 AND kind=$2 AND subject=$3",
            owner_agent, kind, subject)
    except Exception as e:  # noqa: BLE001
        log.debug("corrective_efficacy read failed: %s", e)
        return {"trials": 0, "score": 0.0, "rate": None}
    if row is None:
        return {"trials": 0, "score": 0.0, "rate": None}
    trials = int(row["trials"] or 0)
    score = float(row["score"] or 0.0)
    return {"trials": trials, "score": round(score, 4),
            "rate": round(score / trials, 4) if trials > 0 else None}


# ── Phase 2.5a: Consolidation → capability — graduate a validated hunch+strategy into a durable procedure ──
async def consolidation_candidates(pool, owner_agent: str, *, cap: int | None = None) -> list[dict]:
    """The validated hunch+strategy pairs eligible to GRADUATE into a durable procedure (2.5a): integrated
    FAILURE-kind hunches that carry a corrective_strategy, are WELL-ESTABLISHED (accuracy — live confidence
    >= 0.7, the top band), AND clear the EFFICACY gate (corrective_efficacy rate >= threshold over >= min
    distinct trials — the C1 'mass requirement' that stops a lucky streak becoming a habit), and are
    NOT already consolidated. Ranked strongest-first. Read-only, fail-open → []."""
    rate_min = float(config.settings.reflection_consolidate_efficacy_rate)
    trials_min = int(config.settings.reflection_consolidate_min_trials)
    cap = int(cap if cap is not None else config.settings.reflection_consolidate_cap)
    try:
        await _ensure_table(pool)
        rows = await pool.fetch(
            "SELECT kind, subject, observation, reasoning, corrective_strategy, strength, evidence_count, "
            "last_reinforced, corrective_efficacy_trials AS eff_trials, "
            "corrective_efficacy_score AS eff_score "
            "FROM symbol_self_observations WHERE owner_agent=$1 AND status='integrated' "
            "AND kind = ANY($2::text[]) AND corrective_strategy IS NOT NULL "
            "AND consolidated_procedure_id IS NULL AND corrective_efficacy_trials >= $3",
            owner_agent, list(_FAILURE_KINDS), trials_min)
    except Exception as e:  # noqa: BLE001
        log.debug("consolidation candidates fetch failed: %s", e)
        return []
    out = []
    for r in rows:
        conf, label = _live_confidence(r)                # ACCURACY gate: well-established (decayed-to-now)
        if label != "well-established":
            continue
        trials = int(r["eff_trials"] or 0)
        rate = (float(r["eff_score"] or 0.0) / trials) if trials > 0 else 0.0
        if trials < trials_min or rate < rate_min:       # EFFICACY gate (C1)
            continue
        out.append({"kind": r["kind"], "subject": r["subject"], "observation": r["observation"],
                    "reasoning": r["reasoning"], "strategy": r["corrective_strategy"],
                    "confidence": conf, "efficacy_trials": trials, "efficacy_rate": round(rate, 4)})
    out.sort(key=lambda c: (c["efficacy_rate"], c["confidence"]), reverse=True)
    return out[:max(1, cap)]


async def _mint_consolidated_procedure(pool, owner_agent: str, candidate: dict, embedder) -> int | None:
    """Mint a durable symbol_procedure from a validated hunch+strategy (2.5a): trigger = the hunch's context,
    action = the corrective step. ATOMIC — the lock (`SELECT … FOR UPDATE`), INSERT, and link commit in ONE
    transaction on an acquired connection, so a cancel/failure can NEVER leave a hunch marked 'consolidating'
    with no procedure (the review's P2) and two concurrent ticks can't double-mint (the loser sees a
    non-NULL id under the row lock). Requires a USABLE trigger embedding first — find_matching_procedures
    excludes NULL-embedding rows, so a procedure that could never surface must NOT retire its hunch; leave it
    for a retry. Application counters start at 0 (the procedure earns its own success/trial via plasticity —
    seeding them from efficacy trials would misreport a `hurt`-containing record as flawless); the efficacy
    evidence is kept in metadata. Returns the procedure id or None."""
    import json as _json
    kind, subject = _norm_key(candidate["kind"], candidate["subject"])
    trigger_desc = str(candidate.get("observation") or candidate.get("reasoning") or subject)[:500]
    emb = _embed(embedder, trigger_desc)
    if not emb:                                          # no usable embedding → the procedure could never
        return None                                     # surface; don't retire the hunch — retry next tick
    rate_min = float(config.settings.reflection_consolidate_efficacy_rate)
    trials_min = int(config.settings.reflection_consolidate_min_trials)
    thresh_label = "well-established"
    now = time.time()
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                # RE-READ + RE-VALIDATE every gate UNDER the row lock — a concurrent resolver/record_efficacy
                # may have moved accuracy or efficacy (or cleared the strategy / de-integrated) SINCE the
                # candidate was selected, so a stale candidate must NOT graduate on outdated evidence (the
                # review's P2). The lock also serializes concurrent ticks (the loser sees a non-NULL id).
                row = await conn.fetchrow(
                    "SELECT status, strength, evidence_count, last_reinforced, corrective_strategy, "
                    "corrective_efficacy_trials AS eff_trials, corrective_efficacy_score AS eff_score, "
                    "consolidated_procedure_id FROM symbol_self_observations "
                    "WHERE owner_agent=$1 AND kind=$2 AND subject=$3 FOR UPDATE",
                    owner_agent, kind, subject)
                if row is None or row["consolidated_procedure_id"] is not None:
                    return None                          # hunch gone, or another tick already consolidated it
                strat = str(row["corrective_strategy"] or "")
                _conf, _label = _live_confidence(row)
                trials = int(row["eff_trials"] or 0)
                rate = (float(row["eff_score"] or 0.0) / trials) if trials > 0 else 0.0
                if (row["status"] != "integrated" or not strat or _label != thresh_label
                        or trials < trials_min or rate < rate_min):
                    return None                          # eligibility lapsed since selection — abort the mint
                pid = await conn.fetchval(
                    "INSERT INTO symbol_procedures (name, description, trigger_embedding, trigger_description, "
                    "expected_outcome, success_count, trial_count, avg_confidence, ltp_score, ltd_score, "
                    "metadata) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11::jsonb) RETURNING id",
                    (f"learned: {subject}")[:80], f"When {trigger_desc} — {strat}", emb, trigger_desc, strat,
                    0, 0, float(_conf), 0.1, 0.0,        # counters earn their own way (no misreported 8/8)
                    _json.dumps({"source": "consolidation", "hunch_kind": kind, "hunch_subject": subject,
                                 "efficacy_rate": round(rate, 4), "efficacy_trials": trials}))
                await conn.execute(
                    "UPDATE symbol_self_observations SET consolidated_procedure_id=$4, consolidated_at=$5 "
                    "WHERE owner_agent=$1 AND kind=$2 AND subject=$3", owner_agent, kind, subject, int(pid), now)
                return int(pid)
    except Exception as e:  # noqa: BLE001
        log.debug("consolidation mint failed: %s", e)
        return None


async def consolidate_validated_hunches(pool, owner_agent: str, *, embedder=None,
                                        mint_enabled: bool = False) -> int:
    """Phase 2.5a — the capstone. Graduate validated hunch+strategy pairs (accurate AND efficacious) into
    durable procedures. SHADOW (learning off): LOG the proposed consolidations (Trigger / Action / Efficacy —
    the ledger) and mint NOTHING. Learning on: mint a symbol_procedure per candidate + link it on the
    hunch (consolidated_procedure_id — a PROVENANCE mark that this hunch has graduated). Bounded by
    reflection_consolidate_cap. NOTE (2.5a scope): the C2 single-voice RETIREMENT of the proposition (having
    Surface/Modulate/Guard skip a consolidated hunch) is deferred to 2.5b — because a symbol_procedure surfaces
    via `augment_search`, NOT via the chat deliberation path where the propositions inject, retiring the
    proposition now would leave a guidance gap. 2.5b wires the procedure into the same channel THEN retires the
    proposition (a clean hand-off, no orphaned retirement). Inert unless reflection_consolidate_enabled;
    minting additionally requires ``mint_enabled`` (the dedicated reflection_consolidate_mint flag — 2.5b
    DECOUPLED this from reflection_learning_enabled so "learn what WORKS → consolidate → practice" can run
    while belief-STRENGTH learning stays guarded) AND procedures_enabled. Returns the number minted (0 in
    shadow). Fail-open → 0."""
    if not config.settings.reflection_consolidate_enabled:
        return 0
    cands = await consolidation_candidates(pool, owner_agent)
    if not cands:
        return 0
    if not mint_enabled:                                 # SHADOW: log the ledger, mint nothing
        for c in cands:
            log.info("[consolidation] PROPOSED (shadow): when '%s' → '%s' | efficacy rate=%.2f over %d "
                     "trials, conf=%.2f", str(c.get("observation") or c["subject"])[:80],
                     str(c.get("strategy") or "")[:80], c.get("efficacy_rate") or 0.0,
                     c.get("efficacy_trials") or 0, c.get("confidence") or 0.0)
        return 0
    # A consolidated procedure must be able to SURFACE to carry the default — if procedures are off, minting
    # would silence the hunch (C2 retire) with no replacement (surfacing is gated on procedures_enabled). So
    # require it before graduating, as register_skill does (the review's P2).
    if not config.settings.procedures_enabled:
        log.info("[consolidation] %d candidate(s) ready but NMEM_SYM_PROCEDURES_ENABLED is off — not minting",
                 len(cands))
        return 0
    n = 0
    for c in cands:
        pid = await _mint_consolidated_procedure(pool, owner_agent, c, embedder)
        if pid is not None:
            n += 1
            log.info("[consolidation] GRADUATED hunch '%s/%s' → procedure %d (rate=%.2f, %d trials): %s",
                     c["kind"], c["subject"], pid, c.get("efficacy_rate") or 0.0,
                     c.get("efficacy_trials") or 0, str(c.get("strategy") or "")[:80])
    return n


async def prune_influences(pool, owner_agent: str, *, max_age_s: float = 2592000.0) -> int:
    """Bound the influence ledger — delete rows older than ``max_age`` (default 30d), resolved OR
    stale-pending — so it can't grow without limit (finding MED-1) before/with the 2.1b resolver. Called on
    the reflection cadence. Returns rows removed. Fail-open → 0."""
    now = time.time()
    try:
        await _ensure_table(pool)
        res = await pool.execute(
            "DELETE FROM symbol_self_observation_influences WHERE owner_agent=$1 AND created_at < $2",
            owner_agent, now - float(max_age_s))
        return int(res.split()[-1]) if isinstance(res, str) and res.split()[-1].isdigit() else 0
    except Exception as e:  # noqa: BLE001
        log.debug("prune_influences failed: %s", e)
        return 0


async def pending_influences(pool, owner_agent: str, action_ref) -> list[dict]:
    """The unresolved influences for an action (Phase 2.0) so a caller can attribute the action's outcome
    to each hunch that shaped it — classifying per hunch (confirmed / refuted / abstain) at the granularity
    of the hunch's CLAIM, not the action's overall success. Read-only, fail-open → []."""
    try:
        await _ensure_table(pool)
        rows = await pool.fetch(
            "SELECT id, obs_kind, obs_subject, rung, confidence_at_decision FROM "
            "symbol_self_observation_influences WHERE owner_agent=$1 AND action_ref=$2 AND cause IS NULL "
            "ORDER BY id", owner_agent, str(action_ref))
        return [dict(r) for r in rows]
    except Exception as e:  # noqa: BLE001
        log.debug("pending_influences failed: %s", e)
        return []


# ── Phase 2.1b: the Surface resolver — score pending influences against the reasoning record ─────────
_JUDGE_SYSTEM = (
    "You are judging whether each of your OWN prior self-observations is BORNE OUT by your recent reasoning "
    "record. For each, decide one verdict: 'confirmed' — the record CLEARLY shows this pattern held or "
    "recurred; 'refuted' — the record CLEARLY contradicts it (it did NOT hold this time); or 'abstain' — "
    "the record doesn't clearly bear on it, OR the relevant action failed for a reason UNRELATED to the "
    "observation's claim (a tool/timeout/access error is NOT evidence about the claim). Judge the CLAIM's "
    "ACCURACY — whether your read of yourself was right — NOT whether being aware of it helped. Be "
    "CONSERVATIVE: 'abstain' is the default; choose confirmed/refuted only on clear evidence in the record.\n"
    "When (and only when) your verdict is 'refuted', also return a `reason`: 'data_drift' if the observation "
    "WAS accurate but the situation has since CHANGED (a once-true pattern no longer holds — the world "
    "moved, your reasoning wasn't wrong); 'logic_error' if the inference was FLAWED from the start (you "
    "misread the pattern); or 'epistemic_gap' if your reasoning was SOUND but the record was too SPARSE to "
    "support the conclusion (the evidence was never there — not that it changed, not that you reasoned "
    "badly). data_drift fades the belief gently; epistemic_gap trims it moderately (don't over-trust a "
    "conclusion the data can't carry); logic_error is a real mistake to learn from."
)
_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"},          # the hunch's index in the list (robust key —
                       "verdict": {"type": "string", "enum": list(_VALID_CAUSES)},    # no subject echo)
                       "reason": {"type": "string",                                          # refute only
                                  "enum": ["data_drift", "epistemic_gap", "logic_error"]}},
        "required": ["i", "verdict"],
    }}},
    "required": ["verdicts"],
}


async def _llm_judge_hunches(backends: list, model: str, hunches: list[dict], digest: dict,
                             timeout_s: float) -> dict | None:
    """One LLM call → {index: verdict} for the given hunches (order-aligned with ``hunches``), judged
    against the reasoning digest. Keyed by INDEX not subject, so a model paraphrase/case-change can't drop a
    verdict to abstain (finding MED-1). Returns None on FAILURE (timeout/backend/parse) — distinct from a
    genuine empty result — so the caller leaves the batch pending instead of burning it as abstain
    (finding HIGH-1). Conservative."""
    import asyncio
    import json as _json
    import httpx
    listing = [{"i": i, "kind": h["kind"], "subject": h["subject"], "observation": h.get("observation", ""),
                "reasoning": h.get("reasoning", "")} for i, h in enumerate(hunches)]
    prompt = ("MY RECENT REASONING RECORD:\n" + _build_reflect_prompt(digest, None)[:5000]
              + "\n\nSELF-OBSERVATIONS TO JUDGE (has each been borne out by the record above? return one "
                "verdict per `i`):\n" + _json.dumps(listing)[:4500])

    async def _do() -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _JUDGE_SYSTEM},
                                   {"role": "user", "content": prompt}],
                      "temperature": 0.2, "max_tokens": 700,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema",
                                          "json_schema": {"name": "hunch_verdicts", "schema": _JUDGE_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        return resp.json()

    try:
        payload = await asyncio.wait_for(_do(), timeout=timeout_s + 5.0)
        content = (payload["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            content = content[4:] if content.startswith("json") else content
        data = json.loads(content)
    except Exception as e:  # noqa: BLE001
        log.warning("hunch-judge LLM call failed (batch left pending): %s", e)
        return None                                        # FAILURE ≠ all-abstain — don't consume the batch
    out: dict = {}
    n = len(hunches)
    for v in (data.get("verdicts") if isinstance(data, dict) else None) or []:
        if isinstance(v, dict) and v.get("verdict") in _VALID_CAUSES and isinstance(v.get("i"), int) \
                and 0 <= v["i"] < n:
            reason = (v.get("reason")
                      if v.get("reason") in ("data_drift", "epistemic_gap", "logic_error") else None)
            out[v["i"]] = {"verdict": v["verdict"], "reason": reason}
    return out


# ── Phase 2.3c+: link an injected step back to the pursuit it rode into, so efficacy is graded on the REAL
#    outcome instead of defaulting to 'untested' off a generic digest (the untested-heavy verdict fix) ──────
def _goal_id_from_action_ref(action_ref) -> int | None:
    """Parse the goal id out of a 2.6 pursuit action_ref. The host encodes 'pursuit:<goalid>:<hex>' so the
    resolver can trace an injected step to THIS pursuit's outcome; older/other forms ('pursuit:<hex>',
    'surface:..', 'guard:..', 'modulate:..', an episode id) carry no goal → None. Never raises."""
    if not action_ref or not isinstance(action_ref, str) or not action_ref.startswith("pursuit:"):
        return None
    parts = action_ref.split(":")
    if len(parts) >= 3 and parts[1].isdigit():
        return int(parts[1])
    return None


async def _strategy_application_evidence(pool, owner_agent: str, applications) -> dict:
    """For each (goal_id, injected_at_epoch) a corrective step rode into, a one-line 'what came of it' — the
    objective + the outcome of the SPECIFIC attempt the step was injected into: the goal's FIRST episode
    at/after the injection time (NOT the latest — so a later retry can't be mis-credited, and an episode that
    PREDATES the step is never judged as its result — the review's P2). Prefers the VERIFIED outcome (goal
    resolution, else the episode's verified status) over the executor's raw self-report, and surfaces the
    rejection reason, so a step that led to verification-FAILED work is never scored as a win (the review's
    other P2). Keyed by (goal_id, injected_at). Owner-scoped, fail-open per item → {} (judge then falls back
    to digest-only, i.e. the prior untested-default behaviour)."""
    pairs = []
    seen: set = set()
    for g, t in applications:
        if g is None or t is None:
            continue
        key = (int(g), float(t))
        if key in seen:
            continue
        seen.add(key)
        pairs.append(key)
    if not pairs:
        return {}
    out: dict = {}
    for gid, after in pairs:
        try:
            r = await pool.fetchrow(
                "SELECT g.status AS gstatus, left(g.objective, 160) AS objective, "
                "  e.outcome_status, e.status AS estatus, left(e.lessons, 240) AS lessons, "
                "  left(e.error_text, 160) AS error_text, e.verification_reason, "
                "  left(e.actual_outcome, 300) AS actual_outcome, "      # carries the Slice-A action trace
                "  left(e.attempted_strategy, 240) AS attempted_strategy "  # carries the Slice-B pre-outcome intent
                "FROM symbol_goals g "
                "LEFT JOIN LATERAL (SELECT outcome_status, status, lessons, error_text, verification_reason, "
                "                          actual_outcome, attempted_strategy "
                "                   FROM symbol_episodes ep WHERE ep.goal_id = g.id "
                "                     AND ep.created_at >= to_timestamp($2) "
                "                   ORDER BY ep.created_at ASC LIMIT 1) e ON TRUE "
                "WHERE g.id = $1 AND (g.owner_agent = $3 OR g.owner_agent IS NULL)",
                gid, after, owner_agent)
        except Exception as e:  # noqa: BLE001 — evidence is additive; absence just means digest-only judging
            log.debug("strategy application evidence read failed: %s", e)
            continue
        if r is None:
            continue
        verified = r["gstatus"] or r["estatus"]             # the TRUTH: goal resolution, else verified episode
        raw = r["outcome_status"]                            # the executor's own self-report (may over-claim)
        outcome = verified or raw or "in progress"
        if verified and raw and raw != verified:            # self-report disagrees with verification → flag it
            outcome = f"{verified} (self-reported {raw})"
        line = f"pursuit of '{(r['objective'] or '').strip()}' → {outcome}"
        # rejection reason FIRST so a rosy lesson can't hide why verification failed; lessons only otherwise.
        extra = (r["verification_reason"] or r["error_text"] or r["lessons"] or "").strip().replace(chr(10), " ")
        if extra:
            line += f"; {extra}"
        # Slice A — ATTRIBUTION: the ordered actions actually taken (nmem-act now trails an
        # '— actions: tool(arg), …' trace on actual_outcome). This is what lets the judge decide whether
        # the corrective step was TAKEN (helped/neutral/hurt) vs merely co-present with a success it can't
        # attribute ('inconclusive'). Appended verbatim; the judge matches the step against these actions.
        did = (r["actual_outcome"] or "").strip().replace(chr(10), " ")
        if did:
            line += f" [did: {did}]"
        # Slice B — the PRE-OUTCOME intent (only when the adherence probe actually ran; otherwise the field
        # is just the action_type fallback, which is noise here). Surfaced so the judge can CROSS-CHECK the
        # agent's prediction against the [did:] trace — a claim the trace contradicts must not score 'helped'.
        said = (r["attempted_strategy"] or "").strip().replace(chr(10), " ")
        if said.startswith("pre-outcome intent"):
            line += f" [said: {said}]"
        out[(gid, after)] = line
    return out


# ── Phase 2.3c: the efficacy judge — did the CORRECTIVE STEP help (separate from the hunch's accuracy) ──
_EFFICACY_SYSTEM = (
    "You are judging whether a CORRECTIVE STEP you had given yourself actually HELPED — a question SEPARATE "
    "from whether the underlying pattern was real. For each item you have: the pattern you'd noticed about "
    "yourself (`observation`), the concrete corrective step you offered yourself (`strategy`), where it was "
    "actually applied and what came of it (`applied` — the pursuit(s) this step rode into, each with its "
    "outcome AND a `[did: …]` trace of the ordered tool actions you actually took, e.g. "
    "`[did: … — actions: read_file(path=project_map), grep(pattern=foo)]`; may be empty), and your recent "
    "reasoning record. When `applied` is present, weigh it FIRST — it is the direct outcome of using this "
    "step. Judge the STEP's USEFULNESS, NOT the pattern's accuracy — a perfectly real pattern can carry a "
    "useless or even counterproductive fix.\n"
    "FIRST decide ONE thing from the record: did you actually TAKE an action consistent with the strategy? "
    "Use the `[did: …]` action trace as the primary evidence — match the strategy against those concrete "
    "actions (a step 'cross-reference the path against project_map' is TAKEN if the trace shows a "
    "read/lookup of that map; 'switch to a public-access tool' is TAKEN if the tool actually changed). If an "
    "action consistent with the step appears in the trace, the step WAS taken — do not retreat to "
    "'inconclusive' merely because the pursuit's success had other contributing causes; attribute what the "
    "trace supports. If the trace shows you did something ELSE and never the step, it was NOT taken — UNLESS "
    "the trace ends with a '…(+N)' marker, which means it is TRUNCATED and N further actions are not shown: "
    "then do NOT infer the step was skipped from its absence (the step may be among the omitted actions) — "
    "prefer 'inconclusive' over 'not_applied' in that case.\n"
    "A `[said: pre-outcome intent …]` note (when present) is what you PREDICTED you'd prioritise, recorded "
    "BEFORE you knew the outcome. Treat it as a hypothesis to VERIFY against the `[did: …]` trace, not as "
    "proof: if the trace confirms the predicted step was taken, score its effect; if you claimed a step the "
    "trace does NOT bear out (you may have followed your own looser reading of it) that is a mismatch — score "
    "'not_applied' or 'inconclusive', NEVER 'helped'. The objective trace always wins over the stated intent. "
    "For a REASONING-shaped step that leaves no tool footprint, the intent is your only signal: credit it "
    "only if the outcome is consistent with it and nothing in the trace contradicts it.\n"
    "A) You DID take it — now score its effect:\n"
    "   - 'helped': it improved the outcome (a failure avoided, a loop broken, progress unblocked, uncertainty cut).\n"
    "   - 'neutral': nothing meaningfully changed, OR it added effort/cost with no matching payoff (a fix that "
    "'works' only by doing far more work belongs here).\n"
    "   - 'hurt': it made things WORSE — a NEW failure it introduced, or a wasted detour it caused.\n"
    "   - 'inconclusive': you applied it, but the record does NOT let you tie the outcome to THIS step (the "
    "pursuit succeeded or failed for reasons of its own difficulty or an external blocker, not clearly because "
    "of this step). Application is CONFIRMED; the effect is simply unscorable. Use this rather than forcing "
    "helped/hurt onto an outcome you cannot attribute — and rather than 'untested', since the step WAS taken.\n"
    "B) You did NOT take it — 'not_applied': the record shows you ignored the step and continued the same "
    "failing approach, never switched methods, or kept calling a blocked/failing tool. The step is UNUSED. A "
    "step you never took CANNOT have hurt you: the failure simply recurring is evidence the PATTERN held (the "
    "separate accuracy question), not that this unused step was harmful. NEVER score an ignored step 'hurt' — "
    "'hurt' is strictly for a step you DID take that then backfired.\n"
    "C) The record is SILENT on whether you took it at all — 'untested' (a genuine no-evidence case). Prefer "
    "'not_applied' over 'untested' when there is positive sign the step was skipped; prefer 'inconclusive' over "
    "'untested' when there is positive sign it was taken.\n"
    "Judge the step's MOST RECENT application. If the only sign of success is an OLD episode that predates this "
    "situation — with no fresh evidence the step was applied again and worked THIS time — do not score 'helped' "
    "(use 'inconclusive' or 'untested' per above; don't credit a stale win to a new attempt).\n"
    "Optionally add a one-line `reason`. Be conservative and honest — only 'helped'/'neutral'/'hurt' move the "
    "step's track record, so reserve them for applications whose effect you can actually attribute."
)
_EFFICACY_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"},
                       "efficacy": {"type": "string", "enum": list(_VALID_EFFICACY)},
                       "reason": {"type": "string"}},
        "required": ["i", "efficacy"],
    }}},
    "required": ["verdicts"],
}


async def _llm_judge_efficacy(backends: list, model: str, items: list[dict], digest: dict,
                              timeout_s: float) -> dict | None:
    """One LLM call → {index: {efficacy, reason}} for modulate hunches (order-aligned with ``items``, each
    {observation, strategy}), judged against the reasoning digest. Separate from the accuracy judge so the
    'did the pattern hold' question never contaminates the 'did the fix help' question. Keyed
    by INDEX. Returns None on FAILURE (timeout/backend/parse) so the caller can leave efficacy unstamped and
    retry — distinct from a genuine empty result. Conservative (untested-default)."""
    import asyncio
    import json as _json
    import httpx
    # Whole-item budgeting (NO final mid-JSON slice — the evidence-surface lesson): per-field cap each item,
    # then accumulate WHOLE items up to a char budget. Truncating the serialized array would corrupt a
    # strategy and silently omit the tail — and because accuracy resolution consumes every influence
    # (cause set) in this same pass, an omitted item's efficacy would be lost forever (no later pass re-fetches
    # it). Keeping only whole items in index order preserves index-alignment; any overflow tail simply gets no
    # efficacy verdict this pass (NULL — best-effort, the accepted 2.3c stance). At least one item always fits.
    _FIELD_CAP, _BUDGET = 300, 4500
    listing: list[dict] = []
    used = 0
    for i, it in enumerate(items):
        entry = {"i": i, "observation": str(it.get("observation") or "")[:_FIELD_CAP],
                 "strategy": str(it.get("strategy") or "")[:_FIELD_CAP]}
        # `applied` now carries the attribution evidence (objective + outcome + the Slice-A `[did:]` action
        # trace + the Slice-B `[said:]` pre-outcome intent). It earns the LARGEST cap so the freshest
        # application's trace AND intent both survive serialization — a 600-char cap dropped the trailing
        # `[said:]` entirely, blinding the cross-check (codex P2). The whole-item budget still bounds the batch.
        applied = str(it.get("applied") or "")[:_FIELD_CAP * 4]
        if applied:
            entry["applied"] = applied
        enc = len(_json.dumps(entry))
        if listing and used + enc > _BUDGET:            # stop at the first overflow; keep the whole prefix
            break
        listing.append(entry)
        used += enc
    prompt = ("MY RECENT REASONING RECORD:\n" + _build_reflect_prompt(digest, None)[:5000]
              + "\n\nCORRECTIVE STEPS TO JUDGE (did each help, per the record above? one verdict per `i`):\n"
              + _json.dumps(listing))

    async def _do() -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _EFFICACY_SYSTEM},
                                   {"role": "user", "content": prompt}],
                      "temperature": 0.2, "max_tokens": 700,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema",
                                          "json_schema": {"name": "efficacy_verdicts",
                                                          "schema": _EFFICACY_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        return resp.json()

    try:
        payload = await asyncio.wait_for(_do(), timeout=timeout_s + 5.0)
        content = (payload["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            content = content[4:] if content.startswith("json") else content
        data = json.loads(content)
    except Exception as e:  # noqa: BLE001
        log.warning("efficacy-judge LLM call failed (efficacy left unstamped): %s", e)
        return None
    out: dict = {}
    n = len(items)
    for v in (data.get("verdicts") if isinstance(data, dict) else None) or []:
        if isinstance(v, dict) and v.get("efficacy") in _VALID_EFFICACY and isinstance(v.get("i"), int) \
                and 0 <= v["i"] < n:
            reason = v.get("reason") if isinstance(v.get("reason"), str) else None
            out[v["i"]] = {"efficacy": v["efficacy"], "reason": reason}
    return out


async def resolve_surface_influences(pool, owner_agent: str, backends: list, model: str, *,
                                     max_items: int = 12, timeout_s: float = 30.0,
                                     isolated: bool = False) -> int:
    """Phase 2.1b / 2.3b / 2.4a (deliberation back half — closes the loop): judge recent PENDING
    DECISION-TIME influences (rung 'surface', 'modulate' AND 'guard') against the agent's reasoning record and
    resolve them (confirmed / refuted / abstain, conservative). All three rungs score HUNCH ACCURACY the same
    way — Surface asks 'did I heed/ignore X and did it bear out', Modulate 'did the pattern the corrective step
    targets hold', Guard 'did the well-established failure recur, or did a reasoned bypass succeed' (the
    G3 quiet-it: a bypass-success is 'the failure did NOT hold this time' → refute → the hunch fades out of the
    well-established band, so an over-cautious Guard stops firing). One judgment per HUNCH scores it at most
    once even if it was surfaced AND modulated AND guarded across turns (the sibling influences resolve as
    provenance-only). Runs on the reflection cadence; the strength change applies only when
    reflection_learning_enabled (else shadow). Bounded, fail-open → 0."""
    if not backends or not model:
        return 0
    import time as _time
    _fresh = config.settings.reflection_resolve_fresh_first
    try:
        await _ensure_table(pool)
        # Freshness fix: a busy agent creates influences faster than this bounded pass drains them, so an
        # OLDEST-first queue leaves the resolver permanently days behind — judging stale pursuits while the
        # fresh, evidence-bearing ones (post-attribution traces/intents) never get scored while warm. Judge
        # NEWEST-resolvable-first instead, and sweep the dead-old tail to 'abstain' so it stops clogging.
        if _fresh:
            _now = _time.time()
            _expire = float(config.settings.reflection_resolve_expire_s)
            if _expire > 0:
                try:
                    await pool.execute(
                        "UPDATE symbol_self_observation_influences SET cause='abstain', resolved_at=$2 "
                        "WHERE owner_agent=$1 AND rung IN ('surface','modulate','guard') AND cause IS NULL "
                        "AND created_at < $3", owner_agent, _now, _now - _expire)
                except Exception as e:  # noqa: BLE001 — expiry is housekeeping; never block the judge pass
                    log.debug("resolve_surface_influences expire-sweep failed: %s", e)
            # Grace floor: only judge influences old enough that their pursuit has had time to resolve — else
            # newest-first would score an in-flight pursuit 'untested' and lock it (cause is set once).
            rows = await pool.fetch(
                "SELECT i.id, i.obs_kind, i.obs_subject, i.rung, i.injected_strategy, i.action_ref, i.created_at, "
                "o.observation, o.reasoning, o.claim_form "
                "FROM symbol_self_observation_influences i "
                "JOIN symbol_self_observations o ON o.owner_agent = i.owner_agent "
                "  AND o.kind = i.obs_kind AND o.subject = i.obs_subject "
                "WHERE i.owner_agent = $1 AND i.rung IN ('surface','modulate','guard') AND i.cause IS NULL "
                "  AND i.created_at <= $3 "
                "ORDER BY i.created_at DESC LIMIT $2",
                owner_agent, int(max_items), _now - float(config.settings.reflection_resolve_grace_s))
        else:                                            # legacy: oldest-first, no expiry (byte-identical)
            rows = await pool.fetch(
                "SELECT i.id, i.obs_kind, i.obs_subject, i.rung, i.injected_strategy, i.action_ref, i.created_at, "
                "o.observation, o.reasoning, o.claim_form "
                "FROM symbol_self_observation_influences i "
                "JOIN symbol_self_observations o ON o.owner_agent = i.owner_agent "
                "  AND o.kind = i.obs_kind AND o.subject = i.obs_subject "
                "WHERE i.owner_agent = $1 AND i.rung IN ('surface','modulate','guard') AND i.cause IS NULL "
                "ORDER BY i.created_at ASC LIMIT $2", owner_agent, int(max_items))
    except Exception as e:  # noqa: BLE001
        log.debug("resolve_surface_influences fetch failed: %s", e)
        return 0
    if not rows:
        return 0
    by_hunch: dict = {}
    details: dict = {}
    strategy_ids: dict = {}                             # 2.3c/2.4a: strategy-bearing influence ids per hunch
    strategies: dict = {}                               # 2.3c: the injected corrective strategy per hunch
    applied_goals: dict = {}                            # 2.3c+: goal ids a step rode into, per hunch (ASC → recent last)
    for r in rows:
        key = _norm_key(r["obs_kind"], r["obs_subject"])
        by_hunch.setdefault(key, []).append(int(r["id"]))
        details.setdefault(key, {"kind": key[0], "subject": key[1],
                                 "observation": r["observation"], "reasoning": r["reasoning"],
                                 "claim_form": r["claim_form"]})
        # efficacy applies to any influence that ACTUALLY INJECTED a corrective step — Modulate (always) and
        # Guard when it carried one (G4). Keyed on the INFLUENCE's injected_strategy, not the
        # observation's current one, so a stepless Guard is never credited a phantom step and a strategy
        # derived AFTER this injection can't corrupt the rollup (the review's P2). Surface never has a step.
        if r["rung"] in ("modulate", "guard") and r["injected_strategy"]:
            strategy_ids.setdefault(key, []).append(int(r["id"]))
            if key not in strategies:
                strategies[key] = r["injected_strategy"]
            _gid = _goal_id_from_action_ref(r["action_ref"])    # autonomous-pursuit step → its own outcome (2.3c+)
            if _gid is not None:
                applied_goals.setdefault(key, []).append((_gid, r["created_at"]))
    digest = await _gather_reasoning_digest(pool, owner_agent, isolated=isolated)
    if _digest_is_thin(digest):                         # nothing to judge against yet — leave pending (LOW-4)
        return 0
    keys = list(by_hunch.keys())                        # stable order; verdicts come back index-keyed
    verdicts = await _llm_judge_hunches(backends, model, [details[k] for k in keys], digest, timeout_s)
    if verdicts is None:                                # judge FAILED (not all-abstain) — leave the batch
        return 0                                        # pending for the next tick (HIGH-1), don't burn it
    # 2.3c efficacy: a SEPARATE judgment, same resolver pass + same digest, over just the
    # modulate hunches that carry a strategy — 'did the corrective step help?' It never moves the belief; it
    # bumps the strategy's durable utility rollup and feeds 2.5 Consolidation. Best-effort: a judge failure
    # leaves efficacy unstamped (the accuracy resolution below still runs) — a lost trial, not a lost belief.
    eff_keys = [k for k in keys if strategies.get(k)]
    eff_verdicts: dict = {}
    if eff_keys:
        # 2.3c+: surface what actually came of each step in the pursuit(s) it rode into, so the judge grades on
        # the real outcome (helped/hurt) rather than defaulting to 'untested' off the generic digest.
        all_pairs = [p for k in eff_keys for p in applied_goals.get(k, [])]
        evidence = await _strategy_application_evidence(pool, owner_agent, all_pairs)
        eff_items = []
        for k in eff_keys:
            # Newest application first, EXPLICITLY by injection time — not by fetch order. The fetch is
            # oldest-first (legacy) or newest-first (fresh mode), so relying on reversed(fetch-order) would,
            # under fresh-first, hand the judge the OLDEST applications and drop the newest past the [:3] cap
            # (codex P2). Sort by the (gid, injected_at) pair's timestamp descending so the judge always sees
            # the most recent application's evidence, in both modes.
            _pairs = sorted(applied_goals.get(k, []), key=lambda gt: gt[1] or 0.0, reverse=True)
            apps = [evidence[p] for p in _pairs if p in evidence][:3]      # recent first (explicit)
            eff_items.append({"observation": details[k]["observation"], "strategy": strategies[k],
                              "applied": " | ".join(apps)})
        eff_raw = await _llm_judge_efficacy(backends, model, eff_items, digest, timeout_s)
        if eff_raw:
            eff_verdicts = {eff_keys[i]: ev for i, ev in eff_raw.items() if 0 <= i < len(eff_keys)}
    n = 0
    for i, key in enumerate(keys):
        v = verdicts.get(i) or {}                        # {verdict, reason}; unjudged → abstain
        cause = v.get("verdict", "abstain") if isinstance(v, dict) else "abstain"
        reason = v.get("reason") if isinstance(v, dict) else None
        # Metacognition PHASE-1 SHADOW (record-only, fail-open): independently check THIS hunch-judgment's
        # LLM verdict against recorded Observed evidence, appending one audit row. Changes NOTHING here —
        # no cause, no score, no belief; a failure is swallowed so baseline resolution is unperturbed
        # (behaviour-equivalence). Gated by selfmodel_observed_check (default off). Spec §12/§7.
        if config.settings.selfmodel_observed_check:
            _ids = by_hunch[key]
            try:
                from . import self_corroboration
                await self_corroboration.run_corroboration_check(
                    pool, owner_agent, details[key], cause,
                    scoring_influence_id=(_ids[0] if _ids else None),
                    sibling_influence_ids=_ids[1:])
            except Exception as e:  # noqa: BLE001 — defense-in-depth; the checker is itself fail-open
                log.debug("selfmodel_observed_check wiring error: %s", e)
        for idx, iid in enumerate(by_hunch[key]):
            # score the hunch's ACCURACY at most ONCE per pass (first id); the rest are provenance-only.
            r = await resolve_influence(pool, iid, cause, score=(idx == 0), refute_reason=reason)
            if r is not None:
                n += 1
        # 2.3c: stamp EFFICACY on this hunch's strategy-bearing (modulate/guard) influences — count ONE trial
        # per hunch per pass (the first id), the rest provenance-only, so repeated injections (across turns or
        # via both rungs) don't inflate the track record.
        ev = eff_verdicts.get(key)
        if ev:
            for midx, iid in enumerate(strategy_ids.get(key, [])):
                await record_efficacy(pool, iid, ev.get("efficacy", "untested"),
                                      reason=ev.get("reason"), count_trial=(midx == 0))
    return n


# ── Phase 2.2: the Probe — pick the "unstable middle" and design falsification experiments ──────────
def _select_unstable_middle(rows: list, now: float, cap: int) -> list[dict]:
    """Pure: from candidate observations (each with strength/evidence_count/last_reinforced +
    failure_proximity), keep those in the MODERATE confidence band AND near a failure cluster (the
    'edges where I'm fluently wrong'), ranked by failure-proximity, top-``cap``. Testable without a DB."""
    band_lo = float(config.settings.reflection_probe_band_lo)
    band_hi = float(config.settings.reflection_probe_band_hi)
    floor = float(config.settings.reflection_probe_proximity_floor)
    tau_s = float(config.settings.reflection_decay_tau_s)
    out = []
    for r in rows:
        prox = r.get("failure_proximity")
        if prox is None or float(prox) < floor:          # not near a dead-end cluster
            continue
        live = _decayed(float(r.get("strength") or 0.0), r.get("last_reinforced"), now, tau_s)
        conf, _label = _confidence(live, int(r.get("evidence_count") or 0))
        if not (band_lo <= conf <= band_hi):             # not in the unstable middle (too weak / too settled)
            continue
        out.append({"kind": r["kind"], "subject": r["subject"], "observation": r.get("observation"),
                    "reasoning": r.get("reasoning"), "confidence": conf,
                    "failure_proximity": round(float(prox), 4),
                    "score": round(float(prox), 4)})       # rank by proximity within the band
    out.sort(key=lambda o: o["score"], reverse=True)
    return out[:max(1, cap)]


async def probe_candidates(pool, owner_agent: str, *, limit: int | None = None) -> list[dict]:
    """The UNSTABLE-MIDDLE hunches worth probing: moderate-confidence observations whose reasoning-account
    is close to a FAILURE-kind cluster. One SQL pass (each candidate's max cosine proximity to a
    failure-kind observation) + the pure band/floor selection. Read-only, fail-open → []."""
    cap = int(limit if limit is not None else config.settings.reflection_probe_cap)
    try:
        await _ensure_table(pool)
        rows = await pool.fetch(
            "SELECT c.kind, c.subject, c.observation, c.reasoning, c.strength, c.evidence_count, "
            "       c.last_reinforced, "
            "       (SELECT 1 - (c.reasoning_embedding <=> f.reasoning_embedding) "
            "        FROM symbol_self_observations f "
            "        WHERE f.owner_agent = c.owner_agent AND f.reasoning_embedding IS NOT NULL "
            "          AND f.kind = ANY($2::text[]) AND NOT (f.kind = c.kind AND f.subject = c.subject) "
            "        ORDER BY c.reasoning_embedding <=> f.reasoning_embedding ASC LIMIT 1) AS failure_proximity "
            "FROM symbol_self_observations c "
            "WHERE c.owner_agent = $1 AND c.reasoning_embedding IS NOT NULL "
            "LIMIT 300",                                  # safety bound on the raw fetch (LOW-2); table is pruned
            owner_agent, list(_FAILURE_KINDS))
    except Exception as e:  # noqa: BLE001
        log.debug("probe_candidates fetch failed: %s", e)
        return []
    return _select_unstable_middle([dict(r) for r in rows], time.time(), cap)


_PROBE_SYSTEM = (
    "You are designing FALSIFICATION experiments for your OWN provisional self-observations — small, "
    "purposeful tests to check whether each hunch's CLAIM actually holds, before you rely on it. For each "
    "hunch: state the `claim` (the specific, checkable assertion it makes) in one line, then a `plan` — the "
    "NARROWEST test that would confirm or refute that claim.\n"
    "The probe is EXECUTED by RE-READING your recent reasoning record: a list of recent episodes, each "
    "carrying {action_type, status, predicted_outcome, actual_outcome, confidence_before, confidence_after, "
    "verification_reason, lessons, error_text}. So write the `plan` as a read-only check of a PATTERN over "
    "THAT record — the cleanest evidence is a test that changes nothing. Do NOT cite specific past episode "
    "ids or ranges (they scroll out of the window before the probe runs), do NOT rely on fields the record "
    "lacks (there are no per-episode free-text 'thought'/'plan'/'reasoning' blocks), and do NOT propose "
    "inspecting external files/repos/tools — the executor sees ONLY this record. Examples: for a calibration "
    "/under-confidence hunch — 'across recent episodes, is confidence_before/after systematically low while "
    "status=success?'; for a fixation hunch — 'after a failure, does the next action's type/target CHANGE, "
    "or repeat the same one?'. Keep each plan concrete and minimal — a scalpel, not a sweep.\n"
    "Also classify each probe's `interference`: 'low' if the test only OBSERVES and cannot change the state "
    "of the very thing it's testing; 'high' if the action could MUTATE that state (write/create/delete/send, "
    "or even a 'read' that bumps a last-accessed/lock/counter on the subject). This matters because a "
    "high-interference probe risks FORCING its own hunch to look true by changing the environment it "
    "measures — the observer effect. When unsure, say 'high'."
)
_PROBE_SCHEMA = {
    "type": "object",
    "properties": {"probes": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"}, "claim": {"type": "string"}, "plan": {"type": "string"},
                       "interference": {"type": "string", "enum": ["low", "high"]}},
        "required": ["i", "claim", "plan", "interference"],
    }}},
    "required": ["probes"],
}


async def _llm_design_probes(backends: list, model: str, candidates: list[dict],
                             timeout_s: float) -> dict | None:
    """One LLM call → {index: {claim, plan}} designing a probe per candidate. Returns None on FAILURE
    (distinct from empty) so the caller leaves the cycle for next time. Conservative; read-only-preferred."""
    import asyncio
    import json as _json
    listing = [{"i": i, "kind": c["kind"], "subject": c["subject"], "observation": c.get("observation", ""),
                "reasoning": c.get("reasoning", "")} for i, c in enumerate(candidates)]
    prompt = ("HUNCHES TO DESIGN A FALSIFICATION PROBE FOR (one per `i`):\n" + _json.dumps(listing)[:4500])
    import httpx

    async def _do() -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _PROBE_SYSTEM},
                                   {"role": "user", "content": prompt}],
                      "temperature": 0.3, "max_tokens": 900,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema",
                                          "json_schema": {"name": "probes", "schema": _PROBE_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        return resp.json()

    try:
        payload = await asyncio.wait_for(_do(), timeout=timeout_s + 5.0)
        content = (payload["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            content = content[4:] if content.startswith("json") else content
        data = json.loads(content)
    except Exception as e:  # noqa: BLE001
        log.warning("probe-design LLM call failed (cycle left for next tick): %s", e)
        return None
    out: dict = {}
    n = len(candidates)
    for p in (data.get("probes") if isinstance(data, dict) else None) or []:
        if isinstance(p, dict) and isinstance(p.get("i"), int) and 0 <= p["i"] < n \
                and (p.get("claim") or p.get("plan")):
            # interference defaults to 'high' when missing/unrecognised — conservative: an unclassified
            # probe is treated as observer-effect-risky and flagged for review (the Probe-to-State constraint).
            interference = "low" if p.get("interference") == "low" else "high"
            out[p["i"]] = {"claim": (p.get("claim") or "").strip()[:500],
                           "plan": (p.get("plan") or "").strip()[:800], "interference": interference}
    return out


async def run_probe_cycle(pool, owner_agent: str, backends: list, model: str, *, embedder=None) -> int:
    """Phase 2.2a: autonomously pick the unstable-middle hunches, design a falsification probe for each, and
    LOG the proposal. PROPOSE-ONLY unless reflection_probe_execute — so the target selection + probe design
    are reviewable on live data before any probe runs. One OPEN proposal per hunch (a re-proposal refreshes
    it). Bounded, fail-open → 0. Returns the number of probes proposed."""
    if not config.settings.reflection_probe_enabled or not backends or not model:
        return 0
    cands = await probe_candidates(pool, owner_agent)
    if not cands:
        return 0
    designs = await _llm_design_probes(backends, model, cands, 30.0)
    if designs is None:                                  # design call failed → try again next tick
        return 0
    now = time.time()
    n = 0
    for i, c in enumerate(cands):
        d = designs.get(i)
        if not d:
            continue
        try:
            await pool.execute(
                "INSERT INTO symbol_probe_proposals"
                " (owner_agent, obs_kind, obs_subject, claim, probe_plan, candidate_score, confidence,"
                "  failure_proximity, interference, executed, created_at)"
                " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,false,$10)"
                " ON CONFLICT (owner_agent, obs_kind, obs_subject) WHERE NOT executed DO UPDATE SET"
                "  claim = EXCLUDED.claim, probe_plan = EXCLUDED.probe_plan,"
                "  candidate_score = EXCLUDED.candidate_score, confidence = EXCLUDED.confidence,"
                "  failure_proximity = EXCLUDED.failure_proximity, interference = EXCLUDED.interference,"
                "  created_at = EXCLUDED.created_at",
                owner_agent, c["kind"], c["subject"], d["claim"], d["plan"], c["score"],
                c["confidence"], c["failure_proximity"], d.get("interference", "high"), now)
            n += 1
        except Exception as e:  # noqa: BLE001
            log.debug("probe proposal record failed: %s", e)
    # NOTE: execution (running the probe through the agent's autonomy gate → influence + resolve) is 2.2a';
    # gated behind reflection_probe_execute and deliberately NOT wired here (propose-only rollout).
    await prune_probe_proposals(pool, owner_agent)       # reclaim orphaned/stale proposals (LOW-1)
    return n


async def prune_probe_proposals(pool, owner_agent: str, *, max_age_s: float = 2592000.0) -> int:
    """Bound the probe-proposals log (finding LOW-1): delete any row older than ``max_age`` (30d) and any
    OPEN proposal whose hunch no longer exists (orphaned when the self-observation was pruned) — otherwise
    a faded hunch's open proposal is never re-hit by ON CONFLICT and lingers forever. Fail-open → 0."""
    now = time.time()
    try:
        await _ensure_table(pool)
        res = await pool.execute(
            "DELETE FROM symbol_probe_proposals p WHERE p.owner_agent = $1 AND ("
            "  p.created_at < $2 OR (NOT p.executed AND NOT EXISTS ("
            "    SELECT 1 FROM symbol_self_observations o WHERE o.owner_agent = p.owner_agent "
            "      AND o.kind = p.obs_kind AND o.subject = p.obs_subject)))",
            owner_agent, now - float(max_age_s))
        return int(res.split()[-1]) if isinstance(res, str) and res.split()[-1].isdigit() else 0
    except Exception as e:  # noqa: BLE001
        log.debug("prune_probe_proposals failed: %s", e)
        return 0


# ── Phase 2.2a′: Probe EXECUTION — run LOW-interference probes, close the loop through the ledger ────
_PROBE_RUN_SYSTEM = (
    "You are CARRYING OUT a pre-registered falsification test on one of your OWN provisional "
    "self-observations, then returning a verdict. You are given the hunch, the specific CLAIM the probe "
    "tests, the read-only PLAN, and a digest of your recent reasoning record — a list of recent episodes, "
    "each with {action_type, status, predicted_outcome, actual_outcome, confidence_before, confidence_after, "
    "verification_reason, lessons, error_text}. Execute the plan STRICTLY as a read-only inspection of that "
    "record — you cannot take any action or change anything; reason only over the evidence provided.\n"
    "Return one `verdict`: 'confirmed' — the evidence CLEARLY shows the claim HOLDS; 'refuted' — the "
    "evidence CLEARLY shows the claim is FALSE (e.g. the record shows you DID the thing the claim says you "
    "never do, or the pattern the claim asserts is absent); or 'abstain' — the record does not contain the "
    "evidence the plan needs to settle it (the claim was never actually tested). Be CONSERVATIVE: 'abstain' "
    "is the default; a probe that cannot reach its evidence must abstain, never guess — an untested claim "
    "must not move the belief. Give a one-line `finding` citing what in the record decided it.\n"
    "When (and only when) 'refuted', add a `reason`: 'data_drift' if the claim WAS true but the situation "
    "has since changed; 'logic_error' if the claim's inference was flawed from the start; or 'epistemic_gap' "
    "if your reasoning was sound but the record was too sparse to support the claim."
)
_PROBE_RUN_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": list(_VALID_CAUSES)},
                   "reason": {"type": "string", "enum": ["data_drift", "epistemic_gap", "logic_error"]},
                   "finding": {"type": "string"}},
    "required": ["verdict"],
}


# The falsifiable episode fields a probe adjudicates against — the FULL set the digest carries, INCLUDING
# confidence_before/after + verification_reason. The executor used to drop these, so calibration/verification
# claims had no data to test and every probe ABSTAINED (observed live 2026-09-27). There are NO per-episode
# free-text thought/plan/reasoning blocks — the designer is told not to reference them, and this is exactly
# the surface it must design against.
_PROBE_EVIDENCE_FIELDS = ("id", "action_type", "status", "predicted_outcome", "actual_outcome",
                          "confidence_before", "confidence_after", "verification_reason",
                          "lessons", "error_text")


def _probe_evidence_episodes(digest: dict, *, limit: int = 40, field_cap: int = 300) -> list[dict]:
    """The episode rows a probe is adjudicated against — projected to the falsifiable fields (incl. the
    confidence + verification signals calibration/verification claims need), populated-only and with each
    free-text field capped so a single verbose episode can't blow the prompt budget. Pure, so the
    executor's evidence surface is unit-testable independent of the LLM."""
    out = []
    for e in (digest.get("episodes") or [])[:limit]:
        row = {}
        for k in _PROBE_EVIDENCE_FIELDS:
            v = e.get(k)
            if v in (None, ""):
                continue
            row[k] = v[:field_cap] if isinstance(v, str) else v
        out.append(row)
    return out


async def _llm_run_probe(backends: list, model: str, proposal: dict, digest: dict,
                         timeout_s: float) -> dict | None:
    """Execute ONE read-only probe: adjudicate its CLAIM against the reasoning record (a pre-registered
    falsification test) → {verdict, reason, finding} | None. None on FAILURE (timeout/backend/parse/invalid
    verdict) — leave the proposal OPEN for the next tick rather than burning it. The probe changes NOTHING;
    it reasons only over the digest handed in. Conservative abstain-default. Scope (documented): the evidence
    surface is the agent's own reasoning record — the falsifiable episode fields (_PROBE_EVIDENCE_FIELDS),
    which the DESIGNER is told to design against; anything outside it → abstain (never a fabricated verdict).
    Tool-grounded probes (search memory, inspect a repo) are a later increment that widens BOTH ends."""
    import asyncio
    import json as _json
    import httpx
    # Keep WHOLE episodes within a char budget so the serialized record is ALWAYS valid JSON — never a
    # mid-structure slice that hands the model a corrupt tail (codex). hunch/claim/plan are small; at least
    # the first episode is always kept.
    eps = []
    size = 0
    for e in _probe_evidence_episodes(digest):
        s = len(_json.dumps(e, default=str))
        if eps and size + s > 6500:
            break
        eps.append(e)
        size += s
    body = {"hunch": {"kind": proposal.get("obs_kind"), "subject": proposal.get("obs_subject")},
            "claim": proposal.get("claim") or "", "plan": proposal.get("probe_plan") or "",
            "record": eps}
    prompt = "PROBE TO CARRY OUT (read-only) + YOUR RECORD:\n" + _json.dumps(body, default=str)

    async def _do() -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _PROBE_RUN_SYSTEM},
                                   {"role": "user", "content": prompt}],
                      "temperature": 0.2, "max_tokens": 500,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema",
                                          "json_schema": {"name": "probe_result",
                                                          "schema": _PROBE_RUN_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        return resp.json()

    try:
        payload = await asyncio.wait_for(_do(), timeout=timeout_s + 5.0)
        content = (payload["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            content = content[4:] if content.startswith("json") else content
        data = json.loads(content)
    except Exception as e:  # noqa: BLE001
        log.warning("probe execution LLM call failed (proposal left open): %s", e)
        return None
    verdict = str(data.get("verdict") or "").strip().lower() if isinstance(data, dict) else ""
    if verdict not in _VALID_CAUSES:                     # str() guards a non-string verdict (e.g. 123) —
        return None                                      # the extraction must not raise past the try (LOW-4)
    reason = data.get("reason") if isinstance(data, dict) else None
    reason = reason if reason in ("data_drift", "epistemic_gap", "logic_error") else None
    finding = str(data.get("finding") or "")[:500] if isinstance(data, dict) else ""
    return {"verdict": verdict, "reason": (reason if verdict == "refuted" else None), "finding": finding}


async def run_probe_execution(pool, owner_agent: str, backends: list, model: str, *, embedder=None) -> int:
    """Phase 2.2a′: EXECUTE open LOW-INTERFERENCE probe proposals and close the loop through the learning
    spine. The HARD GATE (the Probe-to-State / observer-effect constraint): only ``interference='low'``
    proposals are ever selected — a high-interference (or unclassified→NULL) probe is NEVER auto-run, because
    it could force its own hunch true by mutating what it measures. Each selected probe is adjudicated
    read-only against the reasoning record (a pre-registered falsification test), recorded as a probe
    influence, and resolved with the verdict — which MOVES the belief only when reflection_learning_enabled
    (else shadow: the ledger + proposal.outcome record what WOULD score). Double-gated: reflection_probe_execute
    turns execution on; reflection_learning_enabled turns belief-moves on. Bounded (reflection_probe_exec_cap
    per tick), idempotent (a marked/resolved proposal is not re-run; a resolved influence is not re-scored),
    fail-open → 0. Returns the number of probes executed."""
    if not config.settings.reflection_probe_execute or not backends or not model:
        return 0
    cap = max(1, int(config.settings.reflection_probe_exec_cap))
    try:
        await _ensure_table(pool)
        rows = await pool.fetch(
            "SELECT id, obs_kind, obs_subject, claim, probe_plan, confidence, interference "
            "FROM symbol_probe_proposals "
            "WHERE owner_agent = $1 AND NOT executed AND interference = 'low' "   # HARD GATE: low only
            "ORDER BY candidate_score DESC NULLS LAST LIMIT $2", owner_agent, cap)
    except Exception as e:  # noqa: BLE001
        log.debug("run_probe_execution fetch failed: %s", e)
        return 0
    if not rows:
        return 0
    digest = await _gather_reasoning_digest(pool, owner_agent, limit=40)
    if _digest_is_thin(digest):                          # no record to test against — leave proposals open
        return 0
    n = 0
    for r in rows:
        prop = dict(r)
        # Defence in depth: never execute anything not explicitly 'low' (the SQL already filters; this guards
        # a future caller/refactor). The observer-effect gate is non-negotiable.
        if (prop.get("interference") or "high") != "low":
            continue
        res = await _llm_run_probe(backends, model, prop, digest, 30.0)
        if res is None:                                  # adjudication failed → leave OPEN, retry next tick
            continue
        verdict, reason = res["verdict"], res.get("reason")
        # Front half: create the ledger row (idempotent on action_ref). If we can't even record the
        # provenance, leave the proposal OPEN and retry — never close a probe with no ledger entry (MED-2).
        iid = await record_influence(pool, owner_agent, prop["obs_kind"], prop["obs_subject"],
                                     action_ref=f"probe:{int(prop['id'])}", rung="probe",
                                     confidence=prop.get("confidence"))
        if iid is None:
            continue
        # Mark the proposal EXECUTED *before* scoring — the durable idempotency token. Once set, the
        # proposal is never re-selected, so the belief-scoring below runs AT MOST ONCE even if it (or its
        # non-atomic ledger-mark inside resolve_influence) fails or the process dies right after: no
        # double belief-move, no verdict-flip on a re-adjudicated retry. A transient failure here (mark not
        # written) leaves the proposal OPEN with nothing yet scored — safe to retry.
        outcome = verdict if not reason else f"{verdict}:{reason}"
        if res.get("finding"):
            outcome = (outcome + " — " + res["finding"])[:800]
        try:
            await pool.execute(
                "UPDATE symbol_probe_proposals SET executed = true, outcome = $2, cause = $3 "
                # NOT executed claim guard so a concurrent execution can't double-mark the same proposal;
                # the resolve_influence claim-first CTE is the belief-move guarantee, this is defence-in-depth.
                "WHERE id = $1 AND NOT executed", int(prop["id"]), outcome, verdict)
        except Exception as e:  # noqa: BLE001
            log.debug("probe execution mark failed (left open, retried next tick): %s", e)
            continue
        # Back half: score the hunch (applies the strength delta iff learning is live; else shadow). Runs at
        # most once because the proposal is now executed. A transient failure here UNDER-counts (leaves the
        # ledger row pending → later pruned) rather than risking a double belief-move — the conservative bias.
        await resolve_influence(pool, iid, verdict, refute_reason=reason)
        n += 1
    return n


# ── Phase 2.3: Modulate — pre-derive a bespoke corrective STRATEGY off the hot path (D1(b)) ──
# The primitives a corrective strategy embodies. "raise-effort" is DELIBERATELY absent ("a
# direction, not a strategy — a somatic command that leads to the very hollow-thinking we're avoiding");
# effort stays a LATENT property of the other five, never a standalone instruction.
_MODULATE_PRIMITIVES = ("verify", "decompose", "try-alternative", "ask", "constrain")

_STRATEGY_SYSTEM = (
    "You are preparing a BESPOKE corrective strategy for one of your OWN validated self-observations — a "
    "concrete next-time step tailored to THIS specific failure pattern, derived now (in a calm, reflective "
    "moment) so it is ready when the pattern recurs mid-task. For each hunch you are given its statement + "
    "the reasoning account of why it holds; output ONE `strategy`: a single concrete, actionable sentence "
    "saying what to DO differently when this pattern shows up. It MUST be actuation, not meta-commentary — "
    "NOT 'think harder', 'be more careful', 'pay attention' (a direction is not a strategy, it's just the "
    "frustration renamed). Ground it in the pattern's specifics. Also tag the closest `primitive`: 'verify' "
    "(check the ground truth before committing), 'decompose' (break into smaller checked steps), "
    "'try-alternative' (pivot to a different approach/tool/path instead of repeating), 'ask' (externalise — "
    "get the missing input from a person/peer), 'constrain' (narrow the search space to cut entropy). If the "
    "hunch is a FACTUAL uncertainty best settled by a read-only check, prefer 'verify' and phrase the "
    "strategy as the specific check."
)
_STRATEGY_SCHEMA = {
    "type": "object",
    "properties": {"strategies": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"}, "strategy": {"type": "string"},
                       "primitive": {"type": "string", "enum": list(_MODULATE_PRIMITIVES)}},
        "required": ["i", "strategy"],
    }}},
    "required": ["strategies"],
}


async def _llm_derive_strategies(backends: list, model: str, hunches: list[dict],
                                 timeout_s: float) -> dict | None:
    """One LLM call → {index: {strategy, primitive}} deriving a bespoke corrective strategy per hunch,
    index-keyed (robust to paraphrase). None on FAILURE (timeout/backend/parse) so the caller retries next
    tick. Off the hot path (reflection tick). Conservative."""
    import asyncio
    import json as _json
    import httpx
    listing = [{"i": i, "kind": h["kind"], "subject": h["subject"], "observation": h.get("observation", ""),
                "reasoning": h.get("reasoning", "")} for i, h in enumerate(hunches)]
    prompt = ("HUNCHES TO DERIVE A CORRECTIVE STRATEGY FOR (one per `i`):\n" + _json.dumps(listing)[:4500])

    async def _do() -> dict:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _STRATEGY_SYSTEM},
                                   {"role": "user", "content": prompt}],
                      "temperature": 0.3, "max_tokens": 700,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema",
                                          "json_schema": {"name": "strategies", "schema": _STRATEGY_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        return resp.json()

    try:
        payload = await asyncio.wait_for(_do(), timeout=timeout_s + 5.0)
        content = (payload["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            content = content[4:] if content.startswith("json") else content
        data = json.loads(content)
    except Exception as e:  # noqa: BLE001
        log.warning("strategy-derive LLM call failed (retried next tick): %s", e)
        return None
    out: dict = {}
    n = len(hunches)
    for s in (data.get("strategies") if isinstance(data, dict) else None) or []:
        if isinstance(s, dict) and isinstance(s.get("i"), int) and 0 <= s["i"] < n and (s.get("strategy")):
            prim = s.get("primitive")
            out[s["i"]] = {"strategy": str(s.get("strategy") or "").strip()[:400],
                           "primitive": prim if prim in _MODULATE_PRIMITIVES else None}
    return out


async def derive_corrective_strategies(pool, owner_agent: str, backends: list, model: str, *,
                                       max_items: int | None = None) -> int:
    """Phase 2.3 Modulate (off-path producer, D1(b)): for INTEGRATED approach-bearing hunches
    (the failure-derived kinds — bias/contradiction/calibration/drift) that carry a reasoning account but no
    corrective strategy yet, derive a bespoke one-line corrective step in the calm reflection tick and STORE
    it on the observation — so the HOT path can later inject something concrete-to-the-pattern (never a
    hollow 'think harder') with no per-turn LLM call. Derive-once (only where the strategy is NULL); the
    strategy is prefixed with its primitive for legible injection. Gated behind reflection_modulate_enabled;
    INERT (nothing consumes corrective_strategy) until the decision-time injection lands. Bounded,
    fail-open → 0. Returns strategies written."""
    if not config.settings.reflection_modulate_enabled or not backends or not model:
        return 0
    cap = int(max_items if max_items is not None else config.settings.reflection_modulate_derive_cap)
    try:
        await _ensure_table(pool)
        rows = await pool.fetch(
            "SELECT kind, subject, observation, reasoning FROM symbol_self_observations "
            "WHERE owner_agent=$1 AND status='integrated' AND kind = ANY($2::text[]) "
            "  AND reasoning IS NOT NULL AND corrective_strategy IS NULL "
            "ORDER BY strength DESC LIMIT $3",
            owner_agent, list(_FAILURE_KINDS), cap)
    except Exception as e:  # noqa: BLE001
        log.debug("derive_corrective_strategies fetch failed: %s", e)
        return 0
    if not rows:
        return 0
    hunches = [{"kind": r["kind"], "subject": r["subject"], "observation": r["observation"],
                "reasoning": r["reasoning"]} for r in rows]
    designs = await _llm_derive_strategies(backends, model, hunches, 30.0)
    if designs is None:                                  # derive call failed → retry next tick
        return 0
    now = time.time()
    n = 0
    for i, r in enumerate(rows):
        d = designs.get(i)
        if not d or not d.get("strategy"):
            continue
        strat = d["strategy"]
        if d.get("primitive"):                           # legible primitive prefix for injection
            strat = f"[{d['primitive']}] {strat}"
        try:
            await pool.execute(
                "UPDATE symbol_self_observations SET corrective_strategy=$4, corrective_strategy_at=$5 "
                # claim guard (codex): only write where still NULL, so a concurrent producer can't overwrite
                # a strategy already derived — derive-once holds even without a serial-tick assumption.
                "WHERE owner_agent=$1 AND kind=$2 AND subject=$3 AND corrective_strategy IS NULL",
                owner_agent, r["kind"], r["subject"], strat[:500], now)
            n += 1
        except Exception as e:  # noqa: BLE001
            log.debug("corrective-strategy store failed: %s", e)
    return n
