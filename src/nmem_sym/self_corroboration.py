"""Self-model Observed-evidence corroboration — metacognition slice, PHASE-1 SHADOW (record-only).

The self-observation confirm/refute verdict (``symbol_self_observation_influences.cause``) is set by an
LLM judge reading recorded evidence as PROSE (same model drafts AND judges the hunch → structurally
confirm-biased), yet it MOVES the persistent self-model belief. This module computes an INDEPENDENT,
DETERMINISTIC verdict from recorded (Observed) evidence and records it next to the LLM verdict in
``metacog_corroboration_audit`` — to MEASURE the un-corroborated-confirm rate (the "hall of mirrors"
size) and the corroborable positive-update rate per kind (the phase-2 anti-starvation gate input).

PHASE-1 is OBSERVATIONAL ONLY: it never changes ``cause``, ``score`` or any belief. It runs on the
reflection cadence (off the hot chat path), on a FAILURE-ISOLATED side path — ``run_corroboration_check``
never raises and never perturbs baseline resolution. Gated by ``NMEM_SYM_SELFMODEL_OBSERVED_CHECK``
(default off). See ``_design/metacog-observed-corroboration-slice-spec.md`` §12/§7.

Honesty contract (codex §7): we accept only a STRICT subset of complete claim forms with an unambiguous
(direction, population, scope); everything else is recorded as a reason-coded ``no_signal`` — NO
classifier, NO free-text interpretation. ``no_signal`` is NOT disagreement. Verdicts are versioned; the
oracle and its caveats are recorded in ``observed_signal`` / ``observed_basis_refs`` so a noisy oracle
shows up in the data rather than silently corrupting the measurement.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

from . import config

log = logging.getLogger(__name__)

CHECK_VERSION = 1

# Oracle tunables (versioned via CHECK_VERSION; conservative for a shadow measurement).
_CALIB_MIN_SAMPLES = 20        # min resolved (grounded|disputed) hypotheses before a calibration verdict
_CALIB_TOLERANCE = 0.10        # |declared_mean_conf - grounded_rate| within this => within_tolerance (no_signal)
_THRASH_MARKER = "repeated attempts made no progress"   # the EXACT established thrash marker (codex C5)
_THRASH_WINDOW_ROWS = 200      # recent-episode window (by row recency; avoids time-type assumptions)
_CLAIM_SNAPSHOT_MAX = 400

_AUDIT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS metacog_corroboration_audit (
    id                    BIGSERIAL PRIMARY KEY,
    owner_agent           TEXT NOT NULL DEFAULT '',
    obs_kind              TEXT NOT NULL DEFAULT '',
    obs_subject           TEXT NOT NULL DEFAULT '',
    scoring_influence_id  BIGINT,
    sibling_influence_ids BIGINT[] NOT NULL DEFAULT '{}',
    llm_cause             TEXT NOT NULL,
    observed_verdict      TEXT NOT NULL
        CHECK (observed_verdict IN ('corroborated','contradicted','no_signal','check_error')),
    no_signal_reason      TEXT NOT NULL DEFAULT '',
    agree                 BOOLEAN,
    observed_signal       TEXT NOT NULL DEFAULT '',
    observed_basis_refs   JSONB NOT NULL DEFAULT '{}'::jsonb,
    claim_snapshot        TEXT NOT NULL DEFAULT '',
    check_version         INTEGER NOT NULL DEFAULT 1,
    created_at            DOUBLE PRECISION NOT NULL DEFAULT 0
)
"""

_ENSURED: set[int] = set()


async def ensure_corroboration_audit(pool) -> None:
    """Lazy, idempotent, once-per-pool. Belt-and-suspenders beside migration 083; cheap enough for the
    reflection cadence and it only runs inside the failure-isolated side path."""
    if id(pool) in _ENSURED:
        return
    await pool.execute(_AUDIT_TABLE_SQL)
    await pool.execute(
        "CREATE INDEX IF NOT EXISTS idx_metacog_corrob_owner_created "
        "ON metacog_corroboration_audit (owner_agent, created_at DESC)")
    await pool.execute(
        "CREATE INDEX IF NOT EXISTS idx_metacog_corrob_kind_verdict "
        "ON metacog_corroboration_audit (owner_agent, obs_kind, observed_verdict)")
    _ENSURED.add(id(pool))


# ---------------------------------------------------------------------------
# Claim parsing — STRICT complete-claim-forms only (codex C1). Returns None => no_signal(reason).
# ---------------------------------------------------------------------------

@dataclass
class ClaimForm:
    kind: str                 # 'calibration' | 'bias'
    direction: str            # 'over' | 'under' (calibration) | 'recurs' (bias/thrash)
    population: str           # 'global'
    scope: str                # 'all_forecasts' | 'thrash'
    raw: str                  # the exact assessed text


_OVER_TOKENS = ("over-confiden", "overconfiden", "over confiden")
_UNDER_TOKENS = ("under-confiden", "underconfiden", "under confiden")
_GLOBAL_TOKENS = ("systemic", "consistent", "chronic", "persistent", "generally", "pervasive", "across the board")
_THRASH_TOKENS = ("thrash", "repetitive", "repeated loop", "repeated attempts", "circl", "dead-end", "dead end",
                  "same approach", "spinning")

# Resilience / failure-handling oracle (episode_resilience.v1). Her self-model is dominated by
# "resilience to X" / "recovery from X" STRENGTH claims; the recorded substrate that bears on them is
# goal-outcome-after-failure-mode. A claim is checkable iff it names a KNOWN failure mode. "resilient"
# means "recovers from X at least as well as baseline"; a recovery rate far below baseline CONTRADICTS a
# resilience claim (e.g. the agent fixates on a wall rather than routing around it).
_RESILIENCE_TOKENS = ("resilien", "recover", "recovery", "persist", "robust", "withstand", "bounce back")
# label -> (claim keywords that select this mode, reason_failed SQL ILIKE pattern on symbol_failures)
_RESILIENCE_MODES = {
    "auth_barrier":    (("auth", "permission", "token", "credential", "barrier", "access"), "%access token%"),
    "repetitive_loop": (("loop", "thrash", "repetit", "circl", "dead-end", "dead end"), "%repetitive loop%"),
    "verification":    (("verification", "verify", "verif"), "%without a passing verification%"),
}
_RESILIENCE_MIN_GOALS = 10        # min terminal goals that hit the mode before a verdict
_RESILIENCE_CONTRADICT_RATIO = 0.5  # recovery < ratio*baseline => contradicted (clearly worse than typical)


def _match_resilience_mode(blob: str) -> str | None:
    for label, (kw, _pat) in _RESILIENCE_MODES.items():
        if any(k in blob for k in kw):
            return label
    return None


def parse_claim(kind: str, subject: str, observation: str | None, reasoning: str | None) -> tuple[ClaimForm | None, str]:
    """Parse a self-observation into a checkable complete claim form, or return (None, reason).

    STRICT: validates the FULL observation text (not just the subject), and only recognizes claims whose
    (direction, population, scope) are unambiguous. Negated / mixed / scoped-but-unspecified claims are
    rejected to ``no_signal`` with a precise reason. Deterministic string logic only — no model."""
    k = (kind or "").strip().lower()
    blob = " ".join(x for x in (subject, observation, reasoning) if x).lower()
    if not blob:
        return None, "empty_claim"
    # Guard against negation/conditionals we cannot safely resolve by keyword presence.
    if any(neg in blob for neg in (" not ", "n't", "unclear", "may be", "might be", "possibly", "uncertain whether")):
        return None, "ambiguous_or_negated"

    if k == "calibration":
        over = any(t in blob for t in _OVER_TOKENS)
        under = any(t in blob for t in _UNDER_TOKENS)
        if over and under:
            return None, "mixed_direction"
        if not (over or under):
            return None, "no_direction"
        if not any(t in blob for t in _GLOBAL_TOKENS):
            return None, "scope_unspecified"     # a scoped (per-domain/skill) calibration claim — deferred
        return ClaimForm(kind="calibration", direction=("over" if over else "under"),
                         population="global", scope="all_forecasts",
                         raw=(observation or subject or "")[:_CLAIM_SNAPSHOT_MAX]), ""

    if k in ("bias", "drift", "contradiction"):
        if any(t in blob for t in _THRASH_TOKENS):
            return ClaimForm(kind="bias", direction="recurs", population="global", scope="thrash",
                             raw=(observation or subject or "")[:_CLAIM_SNAPSHOT_MAX]), ""
        return None, "unsupported_subject"

    if k == "strength":
        # Only resilience/recovery claims that name a KNOWN failure mode are checkable (against
        # goal-outcome-after-failure); skill/trait strengths with no outcome ledger stay no_signal.
        if any(t in blob for t in _RESILIENCE_TOKENS):
            mode = _match_resilience_mode(blob)
            if mode:
                return ClaimForm(kind="resilience", direction="resilient", population=mode,
                                 scope="failure_handling",
                                 raw=(observation or subject or "")[:_CLAIM_SNAPSHOT_MAX]), ""
            return None, "unspecified_mode"
        return None, "unsupported_subject"

    return None, "unsupported_kind"


def parse_claim_form(kind: str, claim_form: dict) -> tuple[ClaimForm | None, str]:
    """Map a DRAFTED structured claim {direction,population,scope} to a checkable ClaimForm, or
    (None, reason). Preferred over free-text parse_claim when present — direction/scope are explicit, so
    the no_direction / scope_unspecified / ambiguous rejections that dominate prose parsing disappear.
    Still bounded to the oracles we actually have (global calibration, recurrence/thrash)."""
    if not isinstance(claim_form, dict):
        return None, "no_claim_form"
    direction = str(claim_form.get("direction") or "").strip().lower()
    population = str(claim_form.get("population") or "").strip().lower()
    scope = str(claim_form.get("scope") or "").strip().lower()
    raw = json.dumps(claim_form, sort_keys=True)[:_CLAIM_SNAPSHOT_MAX]
    if direction in ("recurs", "recurrence", "recurring", "repeats", "repeating"):
        return ClaimForm(kind="bias", direction="recurs", population="global", scope="thrash", raw=raw), ""
    if direction in ("resilient", "recovers", "recovery", "robust", "persistent"):
        mode = _match_resilience_mode(" ".join((population, scope, direction)))
        if mode:
            return ClaimForm(kind="resilience", direction="resilient", population=mode,
                             scope="failure_handling", raw=raw), ""
        return None, "unspecified_mode"
    over = direction in ("over", "overconfident", "over-confident", "overconfidence")
    under = direction in ("under", "underconfident", "under-confident", "underconfidence")
    if over or under:
        # Phase-1 calibration oracle is GLOBAL only; a named/scoped calibration claim is deferred.
        if scope and scope not in ("global", "overall", "all"):
            return None, "scoped_unsupported"
        if population and population not in ("all_forecasts", "global", "all", "forecasts"):
            return None, "scoped_unsupported"
        return ClaimForm(kind="calibration", direction=("over" if over else "under"),
                         population="global", scope="all_forecasts", raw=raw), ""
    return None, "unsupported_claim_form"


# ---------------------------------------------------------------------------
# Observed oracles — deterministic comparisons against recorded evidence.
# Each returns (verdict, signal, basis) where verdict in {corroborated, contradicted, no_signal};
# signal names the oracle+version; basis carries stats/caveats/evidence ids. Raises only on DB error
# (caught by the caller => check_error).
# ---------------------------------------------------------------------------

async def _oracle_calibration(pool, owner: str, claim: ClaimForm) -> tuple[str, str, dict]:
    """Global calibration: does the recorded gap between declared hypothesis confidence and actual
    grounded-rate match the claimed direction? Oracle = symbol_hypotheses.confidence (in [0,1]) vs
    symbol_hypothesis_verdicts (grounded|disputed). CAVEATS (recorded in basis): hypothesis.confidence is
    heterogeneous across producers; the verdict ledger carries no owner (graph-global scope); resolved-only
    => evidence-conditioned. This is a v1 shadow oracle — the shadow measures whether it is informative."""
    row = await pool.fetchrow(
        "SELECT count(*) AS n, avg(h.confidence) AS mean_conf, "
        "  avg(CASE WHEN v.verdict='grounded' THEN 1.0 ELSE 0.0 END) AS grounded_rate "
        "FROM symbol_hypotheses h JOIN symbol_hypothesis_verdicts v ON v.hypothesis_id = h.id "
        "WHERE v.verdict IN ('grounded','disputed') AND h.confidence IS NOT NULL "
        "  AND h.confidence >= 0 AND h.confidence <= 1")
    n = int(row["n"] or 0)
    basis: dict = {"scope": "graph_global", "min_samples": _CALIB_MIN_SAMPLES, "tolerance": _CALIB_TOLERANCE,
                   "caveats": ["confidence_heterogeneous_producers", "verdict_ledger_no_owner",
                               "resolved_only_selection"]}
    signal = "hypothesis_calibration.v1"
    if n < _CALIB_MIN_SAMPLES:
        basis["n"] = n
        return "no_signal", signal, {**basis, "reason": "insufficient_samples"}
    mean_conf = float(row["mean_conf"] or 0.0)
    grounded_rate = float(row["grounded_rate"] or 0.0)
    gap = mean_conf - grounded_rate            # >0 => over-confident, <0 => under-confident (recorded)
    basis.update({"n": n, "mean_declared_conf": round(mean_conf, 4),
                  "actual_grounded_rate": round(grounded_rate, 4), "gap": round(gap, 4)})
    if abs(gap) <= _CALIB_TOLERANCE:
        return "no_signal", signal, {**basis, "reason": "within_tolerance"}
    recorded_dir = "over" if gap > 0 else "under"
    return ("corroborated" if recorded_dir == claim.direction else "contradicted"), signal, basis


async def _oracle_thrash(pool, owner: str, claim: ClaimForm) -> tuple[str, str, dict]:
    """Recurrence (bias/thrash): did the EXACT established thrash marker actually occur in the recent
    owner-scoped episode window? Corroborate on presence; absence is ``no_signal`` (one clean window does
    not refute an occasional tendency — codex C5), never ``contradicted``."""
    signal = "episode_thrash_marker.v1"
    try:
        total = await pool.fetchval(
            "SELECT count(*) FROM (SELECT 1 FROM symbol_episodes WHERE owner_agent=$1 "
            "ORDER BY created_at DESC LIMIT $2) s", owner, _THRASH_WINDOW_ROWS)
    except Exception:
        # owner column / table shape differs — report honestly as no_signal rather than guessing.
        return "no_signal", signal, {"reason": "episode_scope_unavailable"}
    if not total:
        return "no_signal", signal, {"reason": "no_opportunity", "window_rows": _THRASH_WINDOW_ROWS}
    hits = await pool.fetchval(
        "SELECT count(*) FROM (SELECT verification_reason FROM symbol_episodes WHERE owner_agent=$1 "
        "ORDER BY created_at DESC LIMIT $2) s WHERE lower(coalesce(verification_reason,'')) LIKE $3",
        owner, _THRASH_WINDOW_ROWS, f"%{_THRASH_MARKER}%")
    basis = {"scope": "owner_recent_episodes", "window_rows": _THRASH_WINDOW_ROWS,
             "episodes_in_window": int(total), "marker_hits": int(hits or 0), "marker": _THRASH_MARKER}
    if (hits or 0) > 0:
        return "corroborated", signal, basis
    return "no_signal", signal, {**basis, "reason": "no_recurrence_observed"}


async def _oracle_resilience(pool, owner: str, claim: ClaimForm) -> tuple[str, str, dict]:
    """Failure-handling: does the agent RECOVER from the claimed failure mode as well as it does overall?
    Recovery = achieved / (achieved+failed+abandoned) among goals that HIT the mode (via symbol_failures
    situation_key -> goal_id -> symbol_goals.status), vs the owner's baseline recovery. A resilience
    strength claim is corroborated when recovery >= baseline, contradicted when recovery is clearly below
    (< ratio*baseline — the agent fixates rather than routing around), else no_signal. Owner-scoped
    (NULL-owner included for the single-tenant/isolated case, like the reflection digest)."""
    mode = claim.population
    signal = f"episode_resilience.v1:{mode}"
    pat = (_RESILIENCE_MODES.get(mode) or (None, None))[1]
    if not pat:
        return "no_signal", signal, {"reason": "unspecified_mode"}
    base = await pool.fetchrow(
        "SELECT count(*) FILTER (WHERE status='achieved') a, "
        "count(*) FILTER (WHERE status IN ('achieved','failed','abandoned')) t "
        "FROM symbol_goals WHERE (owner_agent=$1 OR owner_agent IS NULL)", owner)
    base_t = int(base["t"] or 0)
    baseline = (int(base["a"] or 0) / base_t) if base_t else None
    row = await pool.fetchrow(
        "WITH hit AS (SELECT DISTINCT split_part(situation_key,'|',2)::bigint gid FROM symbol_failures "
        " WHERE reason_failed ILIKE $2 AND split_part(situation_key,'|',2) ~ '^[0-9]+$') "
        "SELECT count(*) FILTER (WHERE g.status='achieved') a, "
        " count(*) FILTER (WHERE g.status IN ('achieved','failed','abandoned')) t "
        "FROM symbol_goals g JOIN hit ON g.id=hit.gid WHERE (g.owner_agent=$1 OR g.owner_agent IS NULL)",
        owner, pat)
    t = int(row["t"] or 0)
    rec = (int(row["a"] or 0) / t) if t else None
    basis = {"mode": mode, "goals_hit_terminal": t, "recovered": int(row["a"] or 0),
             "recovery_rate": round(rec, 3) if rec is not None else None,
             "baseline_recovery": round(baseline, 3) if baseline is not None else None,
             "min_goals": _RESILIENCE_MIN_GOALS}
    if t < _RESILIENCE_MIN_GOALS or baseline is None or rec is None:
        return "no_signal", signal, {**basis, "reason": "insufficient_samples"}
    if rec >= baseline:
        return "corroborated", signal, basis
    if rec < _RESILIENCE_CONTRADICT_RATIO * baseline:
        return "contradicted", signal, basis
    return "no_signal", signal, {**basis, "reason": "within_band"}


async def _observed_verdict(pool, owner: str, claim: ClaimForm) -> tuple[str, str, dict]:
    if claim.kind == "calibration":
        return await _oracle_calibration(pool, owner, claim)
    if claim.kind == "bias":
        return await _oracle_thrash(pool, owner, claim)
    if claim.kind == "resilience":
        return await _oracle_resilience(pool, owner, claim)
    return "no_signal", "", {"reason": "unsupported_kind"}


def _agree(llm_cause: str, observed_verdict: str) -> bool | None:
    """Agreement is defined ONLY when BOTH sides are assessable confirm/refute. no_signal / check_error /
    abstain => None (codex C4: no_signal is NOT disagreement)."""
    lc = (llm_cause or "").strip().lower()
    if observed_verdict not in ("corroborated", "contradicted") or lc not in ("confirmed", "refuted"):
        return None
    llm_confirmed = (lc == "confirmed")
    observed_confirmed = (observed_verdict == "corroborated")
    return llm_confirmed == observed_confirmed


async def run_corroboration_check(pool, owner_agent: str, hunch: dict, llm_cause: str, *,
                                  scoring_influence_id: int | None,
                                  sibling_influence_ids: list[int] | None = None) -> None:
    """Record-only, failure-isolated. Computes the independent Observed verdict for ONE hunch-judgment and
    appends an audit row. NEVER raises, NEVER touches cause/score/belief. Any failure is swallowed +
    logged at debug (phase-1 must be behaviour-equivalent to baseline)."""
    try:
        kind = str(hunch.get("kind") or "")
        subject = str(hunch.get("subject") or "")
        observation = hunch.get("observation")
        reasoning = hunch.get("reasoning")
        # Prefer the DRAFTED structured claim (explicit direction/scope → no prose ambiguity); fall back to
        # strict free-text parsing when the drafter emitted none (selfmodel_structured_claims off / older row).
        claim_source = "text"
        claim_form_raw = hunch.get("claim_form")
        cf = None
        if claim_form_raw is not None:
            try:
                cf = json.loads(claim_form_raw) if isinstance(claim_form_raw, str) else claim_form_raw
            except Exception:  # noqa: BLE001 — malformed stored claim → fall back to text
                cf = None
        if isinstance(cf, dict):
            claim, reason = parse_claim_form(kind, cf)
            claim_source = "claim_form"
        else:
            claim, reason = parse_claim(kind, subject, observation, reasoning)
        if claim is None:
            verdict, signal, basis = "no_signal", "", {"reason": reason}
        else:
            try:
                verdict, signal, basis = await _observed_verdict(pool, owner_agent, claim)
            except Exception as e:  # noqa: BLE001 — oracle DB error is an audit outcome, not a baseline fault
                log.debug("corroboration oracle failed (%s/%s): %s", kind, subject, e)
                verdict, signal, basis = "check_error", "", {"error": type(e).__name__}
        basis = {**basis, "claim_source": claim_source}
        no_signal_reason = str(basis.get("reason") or "") if verdict == "no_signal" else ""
        agree = _agree(llm_cause, verdict)
        claim_snapshot = (claim.raw if claim is not None
                          else str(observation or subject or "")[:_CLAIM_SNAPSHOT_MAX])
        await ensure_corroboration_audit(pool)
        await pool.execute(
            "INSERT INTO metacog_corroboration_audit "
            "(owner_agent, obs_kind, obs_subject, scoring_influence_id, sibling_influence_ids, llm_cause, "
            " observed_verdict, no_signal_reason, agree, observed_signal, observed_basis_refs, "
            " claim_snapshot, check_version, created_at) "
            "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11::jsonb,$12,$13,$14)",
            owner_agent, kind, subject, scoring_influence_id,
            [int(x) for x in (sibling_influence_ids or [])],
            (llm_cause or "").strip().lower() or "abstain",
            verdict, no_signal_reason, agree, signal, json.dumps(basis),
            claim_snapshot, CHECK_VERSION, time.time())
    except Exception as e:  # noqa: BLE001 — the whole side path is fail-open; baseline must never be perturbed
        log.debug("run_corroboration_check swallowed error: %s", e)
