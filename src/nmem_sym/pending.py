"""Pending utterances — the "worth saying" consumer (Stage ②).

Design: docs/design/desire-to-communicate.md.

The surprise generator (surprise.py) decides, endogenously, that an outcome is worth
remarking on and emits `outcome.surprising`. This module is the first CONSUMER of that
event: it turns the surprise into a **candidate utterance** — the concrete thing the
system has decided is worth saying — and holds it in `symbol_pending_utterances` until
the right moment and recipient (Stages ③ recall / ④ deliver, not yet built).

`worth_saying = surprise_to_me × relevance_to_you`. The generator supplied
`surprise_to_me`; the `relevance_to_you` half now comes from the recipient model
(recipients.py) — `best_match` scores the surprise against the registered recipients and
returns the best addressee + its relevance. With no recipient registered the model is
permissive (relevance 1.0, no addressee), so the consumer still works standalone.

Decoupling mirrors surprise.py/episodes.py: pure `(pool, dict)` in, a dict out, no import
of the executor or any host. Opt-in via `config.PENDING_UTTERANCES_ENABLED`; the
SymbolBridge wires a dedicated `outcome.surprising` subscriber when it is set.
"""
from __future__ import annotations

import json
import logging

from nmem_sym import config, recipients
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)


PENDING_UTTERANCES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_pending_utterances (
    id           BIGSERIAL PRIMARY KEY,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source       TEXT NOT NULL DEFAULT '',   -- surprise key: e.g. 'drive:coherence'
    action_type  TEXT NOT NULL DEFAULT '',
    valence      TEXT NOT NULL DEFAULT '',    -- positive | negative | neutral
    predicted    FLOAT8 NOT NULL DEFAULT 0.0,
    actual       FLOAT8 NOT NULL DEFAULT 0.0,
    delta        FLOAT8 NOT NULL DEFAULT 0.0, -- signed actual - predicted
    magnitude    FLOAT8 NOT NULL DEFAULT 0.0,
    proposal_id  TEXT NOT NULL DEFAULT '',    -- provenance back to the episode
    text         TEXT NOT NULL DEFAULT '',    -- the rendered candidate utterance
    relevance    FLOAT8 NOT NULL DEFAULT 0.0,
    addressee    TEXT NOT NULL DEFAULT '',    -- chosen recipient (recipients.best_match)
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending | delivered | dropped
    delivered_at TIMESTAMPTZ,                  -- set when dispatch delivers it
    trigger_embedding vector(384)              -- utterance-text embedding for opportune recall
);
CREATE INDEX IF NOT EXISTS idx_pending_utterances_status
    ON symbol_pending_utterances (status, created_at DESC);
"""

# Idempotent add for tables created before the embedding column existed.
_PENDING_UTTERANCES_MIGRATE_SQL = (
    "ALTER TABLE symbol_pending_utterances "
    "ADD COLUMN IF NOT EXISTS trigger_embedding vector(384)"
)

_table_ready = False


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def render_utterance(payload: dict) -> str:
    """Render a templated candidate utterance from a surprise payload. Deterministic
    (no LLM) for v1 — testable and cheap; LLM phrasing is a later refinement. The grain
    is deliberately high-level: it names the drive/action that surprised, not internals."""
    source = payload.get("source", "") or "something"
    action = payload.get("action_type", "") or "an action"
    valence = payload.get("valence", "")
    predicted = _f(payload.get("predicted"))
    actual = _f(payload.get("actual"))
    delta = _f(payload.get("delta"))

    if valence == "negative":
        return (f"Heads-up — my {action} for {source} came out at {actual:.2f} versus the "
                f"{predicted:.2f} I'd learned to expect (Δ{delta:+.2f}). Worse than usual.")
    if valence == "positive":
        return (f"Worth flagging — my {action} for {source} went better than I expected: "
                f"{actual:.2f} versus {predicted:.2f} (Δ{delta:+.2f}).")
    return (f"Noticed something with my {action} for {source}: {actual:.2f} versus an "
            f"expected {predicted:.2f} (Δ{delta:+.2f}).")


async def _ensure_table(pool) -> bool:
    """Idempotent lazy DDL so direct/standalone callers work without the migration runner.
    Best-effort."""
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(PENDING_UTTERANCES_TABLE_SQL)
        await pool.execute(_PENDING_UTTERANCES_MIGRATE_SQL)   # add embedding col to old tables
        _table_ready = True
    except Exception as e:
        log.warning("pending_utterances table ensure failed: %s", e)
        return False
    return True


async def consider_utterance(pool, payload: dict, *, emit: bool = True,
                             embedder=None) -> dict | None:
    """Consider one `outcome.surprising` payload for utterance: render it, gate on
    relevance, and (if it clears the gate) persist a `status='pending'` row.

    Returns a dict describing what happened (rendered text, relevance, whether stored and
    the row id) for logging/tests, or ``None`` if persistence failed. A payload that fails
    the relevance gate is returned with ``stored=False`` and is NOT written — it is dropped,
    not recorded, so the store holds only things actually worth saying.
    """
    if not await _ensure_table(pool):
        return None

    text = render_utterance(payload)
    # relevance_to_you + addressee, from the recipient model. Pass the rendered text so the
    # matcher sees the full subject, not just source/action_type.
    addressee, relevance = recipients.best_match({**payload, "text": text}, embedder=embedder)
    valence = payload.get("valence", "") or "neutral"

    result = {
        "source": payload.get("source", ""),
        "action_type": payload.get("action_type", ""),
        "valence": valence,
        "text": text,
        "addressee": addressee,
        "relevance": round(relevance, 4),
        "stored": False,
        "id": None,
    }

    if relevance < config.PENDING_UTTERANCE_MIN_RELEVANCE:
        # Not worth saying to this recipient (per the relevance term) — drop, don't store.
        return result

    # Embed the utterance text for opportune context-recall at dispatch (null if no embedder).
    trig_emb = None
    if embedder is not None:
        vec = recipients._embed(embedder, text)
        if vec is not None:
            trig_emb = json.dumps(vec)

    try:
        uid = await pool.fetchval(
            """
            INSERT INTO symbol_pending_utterances
                (source, action_type, valence, predicted, actual, delta, magnitude,
                 proposal_id, text, relevance, addressee, trigger_embedding, status)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12::vector, 'pending')
            RETURNING id
            """,
            payload.get("source", ""), payload.get("action_type", ""), valence,
            _f(payload.get("predicted")), _f(payload.get("actual")),
            _f(payload.get("delta")), _f(payload.get("magnitude")),
            payload.get("proposal_id", ""), text, relevance, addressee, trig_emb,
        )
    except Exception as e:
        log.warning("consider_utterance: insert failed for (%s, %s): %s",
                    payload.get("source"), payload.get("action_type"), e)
        return None

    result["stored"] = True
    result["id"] = uid
    if emit:
        await viz_emit("utterance.pending", {
            "id": uid, "text": text, "valence": valence,
            "relevance": result["relevance"], "addressee": addressee,
            "source": result["source"], "action_type": result["action_type"],
        })
        log.info("utterance.pending #%s (%s → %s): %s", uid, valence,
                 addressee or "—", text)
    return result
