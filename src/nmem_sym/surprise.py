"""Outcome surprise — endogenous prediction-error on actions.

The "something worth saying" generator (design: docs/design/desire-to-communicate.md).

The drive loop already discharges pressure by the ACHIEVED strength of an action's
outcome (episodes.record_action_outcome → Drive.relieve), but it holds no EXPECTED
value to be *surprised against*. Learning is "the pressure discharged", a purely
observed quantity. To decide — on its own, with no timer and no prompt injection —
that an outcome is *worth remarking on*, the system must commit an expectation and
later measure how far reality departed from it.

This module supplies that missing primitive, and only that. For each
``(source, action_type)`` key it maintains two EWMAs:

    pred_ewma      — running expectation of achieved outcome strength (the prediction)
    surprise_ewma  — running mean of |actual − predicted| (the key's own noise scale)

An outcome is *surprising* when the signed gap ``actual − predicted`` clears **both**
an absolute floor (grain guard — no worth-saying over trivial deltas) **and** a
per-key z-threshold (``magnitude ≥ Z · surprise_ewma`` — "surprising FOR THIS
drive/action", not against a global constant). A perfectly stable key
(``surprise_ewma ≈ 0``) that suddenly deviates above the floor also qualifies — a
settled expectation broken is exactly the surprising case.

When it fires, an endogenous ``outcome.surprising`` event is emitted onto the SAME
drive-event bus that already carries ``prediction.failed`` (drive_events.drive_emit →
SymbolBridge). Both directions fire — better- and worse-than-expected — and the event
carries the *signed* delta plus a ``valence`` so a consumer can tell a win from a
letdown; the *threshold* is on magnitude.

Decoupling mirrors episodes.py: pure ``(pool, floats)`` in, a dict out, no import of
the executor package. Opt-in via ``config.settings.outcome_surprise_enabled``; the baselines
still train while disabled-for-emit only if called — the caller gates the call.
"""
from __future__ import annotations

import logging

from nmem_sym import config
from nmem_sym.drive_events import drive_emit
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)


OUTCOME_EXPECTATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_outcome_expectations (
    source        TEXT NOT NULL,              -- e.g. 'drive:coherence' / 'goal:42'
    action_type   TEXT NOT NULL,
    n             BIGINT NOT NULL DEFAULT 0,  -- observations folded into the baseline
    pred_ewma     FLOAT8 NOT NULL DEFAULT 0.0,-- expectation of achieved strength
    surprise_ewma FLOAT8 NOT NULL DEFAULT 0.0,-- running mean |actual - predicted|
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (source, action_type)
);
"""

_EPS = 1e-9
_table_ready = False


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


async def _ensure_table(pool) -> bool:
    """Idempotent lazy DDL so direct/standalone callers work without the migration
    runner (the bridge ensures it too on the production path). Best-effort."""
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(OUTCOME_EXPECTATIONS_TABLE_SQL)
        _table_ready = True
    except Exception as e:
        log.warning("outcome_expectations table ensure failed: %s", e)
        return False
    return True


async def appraise_outcome(
    pool,
    *,
    source: str,
    action_type: str,
    actual_strength: float,
    proposal_id: str = "",
    emit: bool = True,
) -> dict | None:
    """Appraise one action outcome against this ``(source, action_type)`` key's
    learned expectation, update the baselines, and — if the gap is surprising and
    ``emit`` is set — fire an endogenous ``outcome.surprising`` drive event.

    Returns a dict describing the appraisal (predicted/actual/signed/magnitude/
    surprising/valence/…) for logging and tests, or ``None`` if persistence failed.

    The FIRST observation of a key can never be surprising — no expectation existed
    to be violated — it only seeds the baseline. Subsequent outcomes are measured
    against the EWMA; firing additionally requires ``n ≥ MIN_SAMPLES`` so an
    expectation formed from too little history is treated as noise, not a prediction.

    Read-then-write (not a single atomic upsert) because computing the gap needs the
    *prior* baseline before it is updated; outcomes are recorded serially by the loop,
    so the window is not contended in practice. Best-effort throughout.
    """
    actual = _clamp01(actual_strength)
    if not await _ensure_table(pool):
        return None

    try:
        row = await pool.fetchrow(
            "SELECT n, pred_ewma, surprise_ewma FROM symbol_outcome_expectations "
            "WHERE source = $1 AND action_type = $2",
            source, action_type,
        )
    except Exception as e:
        log.warning("appraise_outcome: read failed for (%s, %s): %s",
                    source, action_type, e)
        return None

    a = max(0.0, min(1.0, config.settings.outcome_surprise_alpha))

    # ── First sight of this key: seed, never surprise ──
    if row is None:
        try:
            await pool.execute(
                "INSERT INTO symbol_outcome_expectations "
                "(source, action_type, n, pred_ewma, surprise_ewma) "
                "VALUES ($1, $2, 1, $3, 0.0) "
                "ON CONFLICT (source, action_type) DO NOTHING",
                source, action_type, actual,
            )
        except Exception as e:
            log.warning("appraise_outcome: seed failed for (%s, %s): %s",
                        source, action_type, e)
            return None
        return {
            "source": source, "action_type": action_type,
            "predicted": actual, "actual": actual,
            "signed": 0.0, "magnitude": 0.0, "scale": 0.0,
            "n_prior": 0, "surprising": False, "valence": "neutral",
            "first_observation": True,
        }

    n_prior = int(row["n"])
    predicted = float(row["pred_ewma"])
    scale = float(row["surprise_ewma"])

    signed = actual - predicted
    magnitude = abs(signed)

    # z-gate relative to the key's OWN noise. A settled key (scale≈0) that deviates
    # above the floor is surprising; otherwise the gap must exceed Z·scale.
    z = magnitude / scale if scale > _EPS else float("inf")
    z_ok = True if scale <= _EPS else (magnitude >= config.settings.outcome_surprise_z * scale)
    surprising = (
        n_prior >= config.settings.outcome_surprise_min_samples
        and magnitude >= config.settings.outcome_surprise_floor
        and z_ok
    )
    valence = "positive" if signed > 0 else ("negative" if signed < 0 else "neutral")

    # ── Always fold this observation into the baselines (keep learning) ──
    new_pred = (1.0 - a) * predicted + a * actual
    new_scale = (1.0 - a) * scale + a * magnitude
    try:
        await pool.execute(
            "UPDATE symbol_outcome_expectations "
            "SET n = n + 1, pred_ewma = $3, surprise_ewma = $4, updated_at = NOW() "
            "WHERE source = $1 AND action_type = $2",
            source, action_type, new_pred, new_scale,
        )
    except Exception as e:
        log.warning("appraise_outcome: update failed for (%s, %s): %s",
                    source, action_type, e)
        return None

    result = {
        "source": source, "action_type": action_type,
        "predicted": round(predicted, 4), "actual": round(actual, 4),
        "signed": round(signed, 4), "magnitude": round(magnitude, 4),
        "scale": round(scale, 4), "z": (round(z, 3) if z != float("inf") else None),
        "n_prior": n_prior, "surprising": surprising, "valence": valence,
        "first_observation": False,
    }

    if surprising and emit:
        payload = {
            "source": source, "action_type": action_type,
            "proposal_id": proposal_id,
            "predicted": result["predicted"], "actual": result["actual"],
            "delta": result["signed"], "magnitude": result["magnitude"],
            "valence": valence,
        }
        # Endogenous — routes onto the same bus as prediction.failed.
        await drive_emit("outcome.surprising", payload)
        await viz_emit("outcome.surprising", payload)
        log.info("outcome.surprising (%s/%s): predicted %.3f got %.3f "
                 "(Δ%+.3f, %s, |z|=%s)", source, action_type, predicted, actual,
                 signed, valence, result["z"])

    return result
