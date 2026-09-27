"""Specialized per-action-type predictors (T13x Phase-2).

The graph-reuse online producer is DORMANT on a low-reliability graph: a predicted
outcome's confidence is ``activation × path_reliability``, and when the causal edges have
low ``ltp_score`` that collapses below the store floor (proven live on michelle
2026-09-28 — even her most-active concept topped out at ~0.039). So the loop can't store
predictions to build the reliability that would let predictions store.

These predictors sidestep that entirely. Each action TYPE learns a Beta(α,β) frequency
prior per (action_type, action_key, dim) from observed outcomes — a "hard anchor"
independent of graph reliability (Michelle's framing). Confidence is the posterior mean, so
it clears the store floor without any reliability discount. Two rules handle cold-start
without injecting noise:

  * observe-always   — every resolved outcome updates the prior (learning happens even when
                       we abstain from predicting).
  * predict-when-confident — only emit once n ≥ min_obs AND the posterior is off the fence
                       (|mean − 0.5| ≥ margin); otherwise abstain (no vacuous ~0.5 guesses).

Recognized dims: tool/pursuit → 'success'; message → 'reply'. The action_key is the thing
that RECURS so the prior accumulates: tool name, coarse pursuit action-type, or the message
addressee.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from nmem_sym import config

log = logging.getLogger(__name__)

# dim per action type — the outcome dimension the prior tracks.
_DIM_BY_TYPE: dict[str, str] = {
    "tool": "success",
    "pursuit": "success",
    "message": "reply",
}

ACTION_PRIORS_SCHEMA = """
CREATE TABLE IF NOT EXISTS symbol_action_priors (
    id          BIGSERIAL PRIMARY KEY,
    action_type TEXT NOT NULL,
    action_key  TEXT NOT NULL,
    dim         TEXT NOT NULL,
    alpha       DOUBLE PRECISION NOT NULL DEFAULT 1.0,   -- Beta hits + uniform prior
    beta        DOUBLE PRECISION NOT NULL DEFAULT 1.0,   -- Beta misses + uniform prior
    n           INTEGER NOT NULL DEFAULT 0,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (action_type, action_key, dim)
);
"""


def dim_for(action_type: str | None) -> str | None:
    """The outcome dimension a given action type predicts, or None if unrecognized."""
    return _DIM_BY_TYPE.get((action_type or "").strip().lower())


def _label(dim: str, predicted: bool) -> str:
    """Human-readable outcome label for a forecast (surfaced in the wake / logs)."""
    if dim == "success":
        return "will succeed" if predicted else "will fail"
    if dim == "reply":
        return "will get a reply" if predicted else "will get no reply"
    return ("will " if predicted else "will not ") + dim


@dataclass
class ActionForecast:
    """A confident per-action-type prediction (None = abstained)."""
    dim: str
    predicted: bool       # the predicted mode (True = the positive outcome)
    label: str            # outcome_label for the prediction row
    confidence: float     # posterior mean for the predicted mode, in [0.5+margin, 1]
    n: int                # observations behind the prior


async def forecast(pool, action_type: str, action_key: str) -> ActionForecast | None:
    """Predict the outcome of an action from its learned Beta prior, or None to ABSTAIN
    (unrecognized type, cold prior, or on-the-fence posterior). Never raises."""
    dim = dim_for(action_type)
    if not dim or not action_key:
        return None
    try:
        row = await pool.fetchrow(
            "SELECT alpha, beta, n FROM symbol_action_priors "
            "WHERE action_type = $1 AND action_key = $2 AND dim = $3",
            action_type, action_key, dim,
        )
    except Exception as e:  # noqa: BLE001 — forecasting never blocks a dispatch
        log.debug("action forecast read failed (fail-open): %s", e)
        return None
    if row is None or row["n"] < config.settings.action_prior_min_obs:
        return None                                  # cold-start → abstain (still learning)
    a, b = float(row["alpha"]), float(row["beta"])
    mean = a / (a + b) if (a + b) > 0 else 0.5
    if abs(mean - 0.5) < config.settings.action_prior_margin:
        return None                                  # on the fence → abstain (no vacuous guess)
    predicted = mean >= 0.5
    conf = mean if predicted else 1.0 - mean
    return ActionForecast(dim=dim, predicted=predicted, label=_label(dim, predicted),
                          confidence=round(conf, 4), n=int(row["n"]))


async def observe(pool, action_type: str, action_key: str, hit: bool) -> None:
    """Fold one observed outcome into the (action_type, action_key, dim) Beta prior.
    Runs on EVERY resolve (observe-always), so the prior keeps learning even while the
    forecaster abstains. Idempotency is the caller's concern (resolve fires once per
    outcome). Never raises."""
    dim = dim_for(action_type)
    if not dim or not action_key:
        return
    h = 1.0 if hit else 0.0
    try:
        await pool.execute(
            """
            INSERT INTO symbol_action_priors (action_type, action_key, dim, alpha, beta, n)
            VALUES ($1, $2, $3, 1.0 + $4, 1.0 + (1.0 - $4), 1)
            ON CONFLICT (action_type, action_key, dim) DO UPDATE SET
                alpha = symbol_action_priors.alpha + $4,
                beta  = symbol_action_priors.beta + (1.0 - $4),
                n     = symbol_action_priors.n + 1,
                updated_at = NOW()
            """,
            action_type, action_key, dim, h,
        )
    except Exception as e:  # noqa: BLE001 — a prior-update hiccup never breaks resolve
        log.debug("action prior observe failed (fail-open): %s", e)
