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

import json
import logging
import math
from dataclasses import dataclass

from nmem_sym import config

log = logging.getLogger(__name__)

# dims per action type — the outcome dimensions each prior tracks. A type can predict more than
# one thing: a message predicts BOTH whether a reply comes ('reply', binary Beta) and how long it
# takes ('latency', continuous running mean±std). Binary dims use alpha/beta; 'latency' uses
# sum_x/sum_x2.
_DIMS_BY_TYPE: dict[str, tuple[str, ...]] = {
    "tool": ("success",),
    "pursuit": ("success",),
    # A message predicts whether a reply comes, how long it takes, how well it lands
    # (valence), how deeply the recipient engages, and the reply's tone.
    "message": ("reply", "latency", "valence", "engagement", "tone"),
}
_BINARY_DIMS = frozenset({"success", "reply"})
_CONTINUOUS_DIMS = frozenset({"latency"})

# Categorical dims: a fixed labelled vocabulary; the model tracks a distribution over these
# buckets and predicts the modal one. Vocabulary size sets the abstention floor (a prediction is
# confident only when the modal bucket beats uniform chance = 1/len by the confidence margin).
_CATEGORICAL_VOCAB: dict[str, tuple[str, ...]] = {
    "valence": ("negative", "neutral", "positive"),
    "engagement": ("ignored", "acknowledged", "answered", "acted_on"),
    "tone": ("warm", "neutral", "curt", "formal", "playful", "frustrated"),
}
_CATEGORICAL_DIMS = frozenset(_CATEGORICAL_VOCAB)


def valence_bucket(v: float) -> str:
    """Map an assessed valence (-1..1, how well a message landed) to a categorical bucket."""
    if v < -0.2:
        return "negative"
    if v > 0.2:
        return "positive"
    return "neutral"


def normalize_bucket(dim: str, raw: str) -> str | None:
    """Map a raw assessment label to a known bucket for `dim`, or None if it isn't in the
    vocabulary (so a stray LLM label is skipped, not stored as a phantom bucket)."""
    vocab = _CATEGORICAL_VOCAB.get(dim)
    if not vocab:
        return None
    r = (raw or "").strip().lower()
    return r if r in vocab else None

# Latency buckets — human-readable, coarse enough that a prediction is falsifiable but useful.
_LATENCY_BUCKETS: tuple[tuple[float, str], ...] = (
    (300.0, "within minutes"),
    (3600.0, "within the hour"),
    (86400.0, "within a day"),
    (float("inf"), "more than a day"),
)


def _latency_bucket(seconds: float) -> str:
    for hi, label in _LATENCY_BUCKETS:
        if seconds <= hi:
            return label
    return _LATENCY_BUCKETS[-1][1]

ACTION_PRIORS_SCHEMA = """
CREATE TABLE IF NOT EXISTS symbol_action_priors (
    id          BIGSERIAL PRIMARY KEY,
    action_type TEXT NOT NULL,
    action_key  TEXT NOT NULL,
    dim         TEXT NOT NULL,
    alpha       DOUBLE PRECISION NOT NULL DEFAULT 1.0,   -- Beta hits + uniform prior (binary dims)
    beta        DOUBLE PRECISION NOT NULL DEFAULT 1.0,   -- Beta misses + uniform prior (binary dims)
    sum_x       DOUBLE PRECISION NOT NULL DEFAULT 0.0,   -- running Σx  (continuous dims, e.g. latency)
    sum_x2      DOUBLE PRECISION NOT NULL DEFAULT 0.0,   -- running Σx² (continuous dims)
    buckets     JSONB NOT NULL DEFAULT '{}'::jsonb,      -- {bucket: count} (categorical dims)
    n           INTEGER NOT NULL DEFAULT 0,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (action_type, action_key, dim)
);
"""


def dims_for(action_type: str | None) -> tuple[str, ...]:
    """The outcome dimensions a given action type predicts, or () if unrecognized."""
    return _DIMS_BY_TYPE.get((action_type or "").strip().lower(), ())


def _label(dim: str, predicted: bool) -> str:
    """Human-readable outcome label for a forecast (surfaced in the wake / logs)."""
    if dim == "success":
        return "will succeed" if predicted else "will fail"
    if dim == "reply":
        return "will get a reply" if predicted else "will get no reply"
    return ("will " if predicted else "will not ") + dim


@dataclass
class ActionForecast:
    """A confident binary per-action-type prediction (None = abstained)."""
    dim: str
    predicted: bool       # the predicted mode (True = the positive outcome)
    label: str            # outcome_label for the prediction row
    confidence: float     # posterior mean for the predicted mode, in [0.5+margin, 1]
    n: int                # observations behind the prior


@dataclass
class LatencyForecast:
    """A confident latency prediction — the predicted bucket + the running mean/std."""
    dim: str              # always 'latency'
    bucket: str           # predicted latency bucket (the resolution target)
    label: str            # outcome_label for the prediction row
    confidence: float     # 1/(1+CV), clamped — how consistent past latencies are
    mean: float           # running mean latency (seconds)
    n: int


async def forecast(pool, action_type: str, action_key: str, dim: str) -> ActionForecast | None:
    """Predict a BINARY dim (success/reply) from its learned Beta prior, or None to ABSTAIN
    (cold prior or on-the-fence posterior). Never raises."""
    if not action_key or dim not in _BINARY_DIMS:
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


async def observe(pool, action_type: str, action_key: str, dim: str, hit: bool) -> None:
    """Fold one observed BINARY outcome into the (action_type, action_key, dim) Beta prior.
    observe-always: runs on EVERY resolve so the prior learns even while the forecaster
    abstains. Never raises."""
    if not action_key or dim not in _BINARY_DIMS:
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


async def forecast_latency(pool, action_type: str, action_key: str) -> LatencyForecast | None:
    """Predict the latency (dim='latency') of an action's response from the running mean/std,
    or None to ABSTAIN (cold, or too variable to call — coefficient of variation ≥ 1, i.e. the
    std is as large as the mean). Confidence = 1/(1+CV): consistent latencies → confident.
    Never raises."""
    if not action_key:
        return None
    try:
        row = await pool.fetchrow(
            "SELECT sum_x, sum_x2, n FROM symbol_action_priors "
            "WHERE action_type = $1 AND action_key = $2 AND dim = 'latency'",
            action_type, action_key,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("latency forecast read failed (fail-open): %s", e)
        return None
    n = int(row["n"])
    if n <= 0 or n < config.settings.action_prior_min_obs:
        return None                                  # n<=0 guard is independent of a 0 min_obs
    mean = float(row["sum_x"]) / n
    var = max(0.0, float(row["sum_x2"]) / n - mean * mean)
    std = math.sqrt(var)
    # Abstain on a non-positive or non-finite mean/std — a poisoned prior (a NaN/inf slipped
    # in) must never produce a confident bogus forecast.
    if mean <= 0 or not math.isfinite(mean) or not math.isfinite(std):
        return None
    cv = std / mean
    if not math.isfinite(cv) or cv >= 1.0:
        return None                                  # too variable → abstain (no vacuous guess)
    conf = round(1.0 / (1.0 + cv), 4)
    bucket = _latency_bucket(mean)
    return LatencyForecast(dim="latency", bucket=bucket, label=f"reply {bucket}",
                           confidence=conf, mean=mean, n=n)


async def observe_latency(pool, action_type: str, action_key: str, seconds: float) -> None:
    """Fold one observed response latency into the (action_type, action_key, 'latency') running
    stats (sum_x, sum_x2, n → online mean/std). Only meaningful when a response actually
    arrived; the caller gates on that. Never raises."""
    if not action_key or seconds is None:
        return
    s = float(seconds)
    # Reject non-finite (NaN/inf) — one poisoned observation permanently contaminates the
    # accumulated sums and every future forecast from this prior.
    if not math.isfinite(s) or s < 0:
        return
    try:
        await pool.execute(
            """
            INSERT INTO symbol_action_priors (action_type, action_key, dim, sum_x, sum_x2, n)
            VALUES ($1, $2, 'latency', $3::float8, $3::float8 * $3::float8, 1)
            ON CONFLICT (action_type, action_key, dim) DO UPDATE SET
                sum_x  = symbol_action_priors.sum_x + $3::float8,
                sum_x2 = symbol_action_priors.sum_x2 + $3::float8 * $3::float8,
                n      = symbol_action_priors.n + 1,
                updated_at = NOW()
            """,
            action_type, action_key, s,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("latency prior observe failed (fail-open): %s", e)


@dataclass
class CategoricalForecast:
    """A confident categorical prediction — the predicted (modal) bucket + its share."""
    dim: str
    bucket: str           # predicted modal bucket (the resolution target)
    label: str            # outcome_label for the prediction row
    confidence: float     # modal share (count / total)
    n: int


def _categorical_label(dim: str, bucket: str) -> str:
    """Human-readable outcome label for a categorical forecast."""
    if dim == "valence":
        return {"positive": "will land well", "negative": "will land badly",
                "neutral": "will land neutrally"}.get(bucket, f"valence: {bucket}")
    if dim == "engagement":
        return f"will be {bucket.replace('_', ' ')}"
    if dim == "tone":
        return f"reply tone: {bucket}"
    return f"{dim}: {bucket}"


async def forecast_categorical(pool, action_type: str, action_key: str, dim: str,
                               ) -> CategoricalForecast | None:
    """Predict the modal bucket of a categorical dim, or None to ABSTAIN (cold, or no bucket
    beats uniform chance = 1/len(vocab) by the confidence margin — i.e. no clear pattern).
    Confidence = the modal bucket's share. Never raises."""
    vocab = _CATEGORICAL_VOCAB.get(dim)
    if not vocab or not action_key:
        return None
    try:
        row = await pool.fetchrow(
            "SELECT buckets, n FROM symbol_action_priors "
            "WHERE action_type = $1 AND action_key = $2 AND dim = $3",
            action_type, action_key, dim,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("categorical forecast read failed (fail-open): %s", e)
        return None
    if row is None or int(row["n"]) < config.settings.action_prior_min_obs:
        return None
    raw = row["buckets"]
    counts = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    # Only count known buckets (a stray label never wins or inflates the total).
    counts = {b: int(c) for b, c in counts.items() if b in vocab and int(c) > 0}
    total = sum(counts.values())
    if total <= 0:
        return None
    bucket, cnt = max(counts.items(), key=lambda kv: kv[1])
    frac = cnt / total
    # Confident only when the modal bucket beats uniform chance by the margin — adapts to the
    # number of buckets (a 6-way tone needs less dominance than a 3-way valence to be notable).
    if frac < (1.0 / len(vocab)) + config.settings.action_prior_margin:
        return None
    return CategoricalForecast(dim=dim, bucket=bucket, label=_categorical_label(dim, bucket),
                               confidence=round(frac, 4), n=int(row["n"]))


async def observe_categorical(pool, action_type: str, action_key: str, dim: str,
                              bucket: str) -> None:
    """Increment the (action_type, action_key, dim) bucket counter. Skips an out-of-vocabulary
    bucket (never manufactures a phantom category). Never raises."""
    b = normalize_bucket(dim, bucket)
    if not action_key or b is None:
        return
    try:
        await pool.execute(
            """
            INSERT INTO symbol_action_priors (action_type, action_key, dim, buckets, n)
            VALUES ($1, $2, $3, jsonb_build_object($4::text, 1), 1)
            ON CONFLICT (action_type, action_key, dim) DO UPDATE SET
                buckets = jsonb_set(
                    COALESCE(symbol_action_priors.buckets, '{}'::jsonb), ARRAY[$4::text],
                    to_jsonb(COALESCE((symbol_action_priors.buckets->>$4)::int, 0) + 1)),
                n = symbol_action_priors.n + 1,
                updated_at = NOW()
            """,
            action_type, action_key, dim, b,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("categorical prior observe failed (fail-open): %s", e)
