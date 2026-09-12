"""Typed world-model — P(S′|S,A) over observed transitions (Slice D+, Gap 4a).

A forward model: from a situation S, if I take action A, what next-state S′ tends to follow?
Accumulated as observed counts at outcome ("grounding") time and read back as a Laplace-
smoothed distribution. This is distinct from the surprise appraiser (which tracks a scalar
strength EWMA per (source, action_type)): here we keep the full *distribution over discrete
next-states*, so the model can say "code_fix from a coherence-drive situation → success 55%,
failure 35%, blocked 10%", not just an expected magnitude.

State/next-state are intentionally coarse in this first cut — S = the ``source`` context that
motivated the action, S′ = the outcome ``status`` category — because that's the structure the
episode stream actually carries. The (state, action, next_state) schema is richer-signature
ready: swap in a situation embedding / resulting-situation signature later without changing the
inference. (The design flagged this as the deferred "smallest first step": a counts table.)

Opt-in via ``NMEM_SYM_WORLD_MODEL`` (default off → no table, no recording, byte-identical).
Best-effort: recording never breaks the outcome path; inference fails open to an empty model.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)

_table_ready = False

# Laplace/additive smoothing so an unobserved next-state keeps a small non-zero probability
# (an action tried a handful of times shouldn't assert a 100% outcome).
_SMOOTHING = 0.5

# The v1 next-state space (outcome status). Smoothing spans the FULL support — not just the
# observed rows — so a single observation can't become a certain prediction (codex P2).
_STATUS_SUPPORT = ("success", "failure", "blocked", "error")

SYMBOL_TRANSITIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_transitions (
    id          BIGSERIAL PRIMARY KEY,
    agent_id    TEXT NOT NULL DEFAULT '',
    state_sig   TEXT NOT NULL,               -- S: the situation signature (v1: source context)
    action      TEXT NOT NULL,               -- A: the action_type
    next_state  TEXT NOT NULL,               -- S': the observed next-state (v1: outcome status)
    count       INT NOT NULL DEFAULT 0,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, state_sig, action, next_state)
);
CREATE INDEX IF NOT EXISTS idx_transitions_sa
    ON symbol_transitions (agent_id, state_sig, action);
"""

_UPSERT_SQL = """
INSERT INTO symbol_transitions (agent_id, state_sig, action, next_state, count, updated_at)
VALUES ($1, $2, $3, $4, 1, NOW())
ON CONFLICT (agent_id, state_sig, action, next_state) DO UPDATE SET
    count = symbol_transitions.count + 1,
    updated_at = NOW()
"""

_FETCH_SQL = """
SELECT next_state, count FROM symbol_transitions
WHERE agent_id = $1 AND state_sig = $2 AND action = $3
"""


@dataclass
class TransitionModel:
    """The predicted next-state distribution for one (state, action)."""
    state_sig: str
    action: str
    total: int                                    # observed transitions from (S, A)
    probabilities: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def most_likely(self) -> str | None:
        return max(self.probabilities, key=self.probabilities.get) if self.probabilities else None


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(SYMBOL_TRANSITIONS_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_transitions table ensure failed: %s", e)
        return False
    return True


async def record_transition(pool, *, state: str, action: str, next_state: str,
                            agent_id: str = "") -> bool:
    """Accumulate one observed S→A→S′ transition. No-op (returns False) unless
    ``WORLD_MODEL_ENABLED``; best-effort — never raises into the outcome path."""
    if not getattr(config.settings, "world_model_enabled", False):
        return False
    if not (state and action and next_state):
        return False
    if not await _ensure_table(pool):
        return False
    try:
        await pool.execute(_UPSERT_SQL, agent_id, state, action, next_state)
        await viz_emit("worldmodel.transition", {
            "state": state[:120], "action": action[:120], "next_state": next_state[:120],
        })
        return True
    except Exception as e:  # noqa: BLE001
        log.debug("record_transition failed (non-fatal): %s", e)
        return False


def _infer(counts: dict[str, int], *, support: tuple[str, ...] | None = None,
           smoothing: float = _SMOOTHING) -> dict[str, float]:
    """Laplace-smoothed P(S′|S,A) over the FULL next-state support — not just the observed
    rows — so a single observation can't become a certain prediction (an unobserved status
    keeps a small non-zero probability). ``support`` defaults to the outcome-status space;
    any observed state outside it is folded in. Pure — unit-testable. Empty counts (no data
    yet) → {} (don't fabricate a distribution from nothing)."""
    if not counts:
        return {}
    support_set = (set(support) if support is not None else set(_STATUS_SUPPORT)) | set(counts)
    k = len(support_set)
    denom = sum(counts.values()) + smoothing * k
    return {ns: (counts.get(ns, 0) + smoothing) / denom for ns in support_set}


async def predict_next_state(pool, state: str, action: str, *,
                             agent_id: str = "") -> TransitionModel | None:
    """Read P(S′|S,A): the Laplace-smoothed next-state distribution for ``(state, action)``,
    or None if disabled / never observed / on error. Best-effort (fails open to None)."""
    if not getattr(config.settings, "world_model_enabled", False):
        return None
    try:
        rows = await pool.fetch(_FETCH_SQL, agent_id, state, action)
    except Exception as e:  # noqa: BLE001
        log.debug("predict_next_state failed (fail-open to None): %s", e)
        return None
    if not rows:
        return None
    counts = {r["next_state"]: int(r["count"]) for r in rows}
    probs = _infer(counts)
    predicted = max(probs, key=probs.get) if probs else None
    await viz_emit("worldmodel.prediction", {
        "action": action[:120], "predicted": (predicted[:120] if predicted else None),
    })
    return TransitionModel(state_sig=state, action=action, total=sum(counts.values()),
                           probabilities=probs, counts=counts)
