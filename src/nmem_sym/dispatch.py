"""Dispatch — deliver pending utterances at the opportune moment (Stages ③ + ④).

Design: docs/design/desire-to-communicate.md.

Stage ② stored what's worth saying. This is the last mile: decide *when* to say it and
*actually say it*. The trigger is **presence**, not a timer — the host calls
`dispatch_pending` when a recipient becomes reachable (e.g. a live channel opens), which is
the endogenous "right moment". For each pending utterance addressed to a now-present
recipient, the **social-cost gate** decides whether it's worth the interruption:

    worth = magnitude · relevance − interrupt_cost  ≥  threshold

Utterances that clear the gate are handed to an **injected `deliver` callable** and marked
`delivered`; the rest stay `pending` for a later moment. Delivery is injected so nmem-sym
never depends on a channel — the host supplies the callable (dj-twin `/api/say`, Teams, …),
keeping this package agent-agnostic (same discipline as the recipient model and nmem-act).
"""
from __future__ import annotations

import json
import logging
from typing import Awaitable, Callable

from nmem_sym import config, recipients
from nmem_sym.recipients import Recipient, worth_score, _embed
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)

# deliver(utterance: dict, recipient: Recipient) -> bool  (True = delivered)
DeliverFn = Callable[[dict, Recipient], Awaitable[bool]]


async def dispatch_pending(
    pool,
    deliver: DeliverFn,
    *,
    limit: int | None = None,
    worth_threshold: float | None = None,
    embedder=None,
    context: str | None = None,
) -> list[dict]:
    """Consider pending utterances for delivery NOW and deliver the ones worth it.

    A row delivers only when its addressee is a **registered, `present_now`** recipient and
    `worth ≥ worth_threshold`. Base worth is `magnitude·relevance − interrupt_cost`; when a
    live `context` (the current conversation topic) and an `embedder` are supplied, an
    on-topic utterance is BOOSTED — `worth = magnitude·relevance·(1 + BOOST·ctx_sim) −
    interrupt_cost` — where `ctx_sim ∈ [0,1]` is cosine of the context against the utterance's
    stored embedding (clamped ≥0 so it only ever boosts, never suppresses; the "boost, don't
    gate" choice). No context/embedding → base worth, unchanged. Delivered rows are marked
    `status='delivered'`; the rest stay `pending`. Best-effort: a `deliver` that raises or
    returns falsy leaves the row pending.
    """
    threshold = (config.PENDING_UTTERANCE_WORTH_THRESHOLD
                 if worth_threshold is None else worth_threshold)
    lim = limit if limit is not None else config.PENDING_DISPATCH_BATCH
    boost_w = config.PENDING_UTTERANCE_CONTEXT_BOOST

    ctx_emb = None
    if embedder is not None and context and boost_w > 0:
        vec = _embed(embedder, context)          # skip the embed + SQL cosine when boost is off
        if vec is not None:
            ctx_emb = json.dumps(vec)

    try:
        rows = await pool.fetch(
            """
            SELECT id, source, action_type, valence, predicted, actual, delta, magnitude,
                   relevance, addressee, text,
                   CASE WHEN $1::vector IS NOT NULL AND trigger_embedding IS NOT NULL
                        THEN GREATEST(0.0, 1.0 - (trigger_embedding <=> $1::vector))
                        ELSE NULL END AS ctx_sim
            FROM symbol_pending_utterances
            WHERE status = 'pending'
            ORDER BY created_at
            LIMIT $2
            """,
            ctx_emb, lim,
        )
    except Exception as e:
        log.warning("dispatch_pending: load failed: %s", e)
        return []

    by_id = {r.id: r for r in recipients.get_recipients()}
    delivered: list[dict] = []

    for row in rows:
        addressee = row["addressee"]
        recipient = by_id.get(addressee)
        # Can only deliver to a known recipient who is reachable right now.
        if recipient is None or not recipient.present_now:
            continue
        ctx_sim = row.get("ctx_sim")
        boost = 1.0 + boost_w * ctx_sim if ctx_sim is not None else 1.0
        worth = (float(row["magnitude"]) * float(row["relevance"]) * boost
                 - recipient.interrupt_cost)
        if worth < threshold:
            continue  # not worth the interruption at this recipient's cost (even boosted)

        utterance = {
            "id": row["id"], "text": row["text"], "valence": row["valence"],
            "source": row["source"], "action_type": row["action_type"],
            "magnitude": float(row["magnitude"]), "relevance": float(row["relevance"]),
            "ctx_sim": round(ctx_sim, 4) if ctx_sim is not None else None,
            "worth": round(worth, 4), "addressee": addressee,
        }
        try:
            ok = await deliver(utterance, recipient)
        except Exception as e:
            log.warning("dispatch_pending: deliver raised for #%s: %s", row["id"], e)
            ok = False
        if not ok:
            continue  # leave pending; try again next opportune moment

        try:
            await pool.execute(
                "UPDATE symbol_pending_utterances "
                "SET status = 'delivered', delivered_at = NOW() WHERE id = $1",
                row["id"],
            )
        except Exception as e:
            log.warning("dispatch_pending: mark-delivered failed for #%s: %s", row["id"], e)
            # Delivered but not marked — surface it; do not re-deliver blindly next call.
        delivered.append(utterance)
        await viz_emit("utterance.delivered", {
            "id": row["id"], "text": row["text"], "addressee": addressee,
            "valence": row["valence"], "worth": utterance["worth"],
        })
        log.info("utterance.delivered #%s → %s (worth %.3f): %s",
                 row["id"], addressee, worth, row["text"])

    return delivered
