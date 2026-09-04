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

import logging
from typing import Awaitable, Callable

from nmem_sym import config, recipients
from nmem_sym.recipients import Recipient, worth_score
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
) -> list[dict]:
    """Consider pending utterances for delivery NOW and deliver the ones worth it.

    A row delivers only when its addressee is a **registered, `present_now`** recipient and
    `worth = magnitude·relevance − interrupt_cost ≥ worth_threshold`. Delivered rows are
    marked `status='delivered'` (with `delivered_at`); everything else is left `pending` for
    a future moment. Returns the list of delivered utterances (dicts). Best-effort: a
    `deliver` that raises or returns falsy leaves the row pending.
    """
    threshold = (config.PENDING_UTTERANCE_WORTH_THRESHOLD
                 if worth_threshold is None else worth_threshold)
    lim = limit if limit is not None else config.PENDING_DISPATCH_BATCH

    try:
        rows = await pool.fetch(
            """
            SELECT id, source, action_type, valence, predicted, actual, delta, magnitude,
                   relevance, addressee, text
            FROM symbol_pending_utterances
            WHERE status = 'pending'
            ORDER BY created_at
            LIMIT $1
            """,
            lim,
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
        worth = worth_score(float(row["magnitude"]), float(row["relevance"]),
                            recipient.interrupt_cost)
        if worth < threshold:
            continue  # not worth the interruption at this recipient's cost

        utterance = {
            "id": row["id"], "text": row["text"], "valence": row["valence"],
            "source": row["source"], "action_type": row["action_type"],
            "magnitude": float(row["magnitude"]), "relevance": float(row["relevance"]),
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
