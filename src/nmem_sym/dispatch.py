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
never depends on a channel — the host supplies the callable (a companion `/api/say`, Teams, …),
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


async def _release_lease(pool, utterance_id, lease_ts) -> None:
    """T085: release an in-flight delivery LEASE back to 'pending' after a failed delivery. Fenced by
    the lease timestamp (``delivered_at`` at claim time is the ownership token) so an EXPIRED
    dispatcher whose row a later dispatch already reclaimed and re-leased can't clobber that fresh
    lease — the token won't match. Best-effort — if it fails, the stale-lease sweep reclaims it."""
    try:
        await pool.execute(
            "UPDATE symbol_pending_utterances SET status = 'pending', delivered_at = NULL "
            "WHERE id = $1 AND status = 'delivering' AND delivered_at = $2",
            utterance_id, lease_ts,
        )
    except Exception as e:
        log.warning("dispatch_pending: release lease failed for #%s: %s", utterance_id, e)


def _row_substance(row) -> dict:
    """Parse the row's stored `substance` JSONB → dict (asyncpg may hand it back as a JSON str
    or an already-decoded dict, depending on codec). Anything unexpected → {}."""
    s = row.get("substance")
    if isinstance(s, dict):
        return s
    if isinstance(s, str) and s:
        try:
            d = json.loads(s)
            return d if isinstance(d, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


async def _compose_for_delivery(row, recipient: Recipient, context: str | None, llm) -> str:
    """Compose the message to actually deliver, from the row's stored plan (`substance`) situated
    by the live `context` and the `recipient`. Returns '' on any failure so the caller keeps the
    stored candidate text. Best-effort — a composition hiccup must never drop a delivery."""
    from nmem_sym.pending import render_utterance
    payload = {k: row[k] for k in ("source", "action_type", "valence",
                                   "predicted", "actual", "delta", "magnitude")}
    # render_utterance branches on the speech act (an ASK must recompose as a QUESTION, not a TELL
    # surprise report). Carry it so a delivered ASK keeps its shape (slice 3a). Missing/legacy rows
    # default to 'tell' — byte-identical to pre-3a behaviour.
    payload["speech_act"] = (row["speech_act"] if "speech_act" in row.keys() else None) or "tell"
    try:
        return await render_utterance(
            payload, llm=llm, substance=_row_substance(row),
            context=context, recipient_name=getattr(recipient, "name", "") or "")
    except Exception as e:  # noqa: BLE001 — fall back to the stored candidate text
        log.warning("dispatch_pending: compose-at-delivery failed for #%s: %s", row["id"], e)
        return ""


async def dispatch_pending(
    pool,
    deliver: DeliverFn,
    *,
    limit: int | None = None,
    worth_threshold: float | None = None,
    embedder=None,
    context: str | None = None,
    llm=None,
    order_by: str = "fifo",
    addressee: str | None = None,
    exclude_ids: list | None = None,
    include_relate: bool = False,
    include_ask: bool = True,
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

    Compose-at-delivery (2b): when `pending_utterance_compose_at_delivery` is on and an `llm`
    is supplied, the message actually delivered is composed HERE — from the row's stored plan
    (`substance`) and situated by the live `context` + the recipient — rather than the mint-time
    candidate `text`. This is the "store a plan, compose per-recipient at the opportune moment"
    step; it only runs for rows that already cleared the worth gate, and falls back to the
    stored `text` on any failure. Off → the stored `text` is delivered verbatim (byte-identical).
    """
    threshold = (config.settings.pending_utterance_worth_threshold
                 if worth_threshold is None else worth_threshold)
    lim = limit if limit is not None else config.settings.pending_dispatch_batch
    boost_w = config.settings.pending_utterance_context_boost
    cv_on = config.settings.pending_utterance_comms_value

    ctx_emb = None
    if embedder is not None and context and boost_w > 0:
        vec = _embed(embedder, context)          # skip the embed + SQL cosine when boost is off
        if vec is not None:
            ctx_emb = json.dumps(vec)

    ctx_sql = ("CASE WHEN $1::vector IS NOT NULL AND p.trigger_embedding IS NOT NULL "
               "THEN GREATEST(0.0, 1.0 - (p.trigger_embedding <=> $1::vector)) "
               "ELSE NULL END AS ctx_sim")
    # Learned comms-value (Phase 1): only join the response-EWMA when the flag is on, so the
    # off-path is byte-identical (no join, no dependency on symbol_outcome_expectations).
    if cv_on:
        cv_sql = ("CASE WHEN e.n >= $3 THEN 0.5 + e.pred_ewma ELSE NULL END AS comms_value")
        join_sql = ("LEFT JOIN symbol_outcome_expectations e "
                    "ON e.source = 'comms:' || p.source AND e.action_type = p.action_type")
        params = [ctx_emb, lim, config.settings.pending_utterance_comms_value_min_samples]
    else:
        cv_sql, join_sql, params = "NULL AS comms_value", "", [ctx_emb, lim]

    # Ordering: 'fifo' (default, unchanged) says the oldest worth-saying thing first. 'relevance'
    # ranks the most ON-TOPIC note first (ctx_sim, then magnitude·relevance), so a note that bears on
    # the CURRENT conversation surfaces at its moment instead of being starved behind an old backlog —
    # what a proactive chat delivery wants. NULLS LAST keeps a no-context call falling back to worth
    # then recency. The clause is a fixed allow-listed string (never interpolated input).
    order_sql = ("ctx_sim DESC NULLS LAST, p.magnitude * p.relevance DESC, p.created_at ASC"
                 if order_by == "relevance" else "p.created_at")
    # RELATE (companion social outreach) is excluded by default — it's delivered by the host CommsLoop
    # over voice. A chat host with no voice CommsLoop opts IN (include_relate=True) to surface a relate
    # into the conversation instead; it must then reciprocate the delivered relate (record_comms_response)
    # so the social drive discharges. request_action stays excluded always (it's the delegation queue).
    relate_clause = "" if include_relate else "AND p.speech_act IS DISTINCT FROM 'relate'"
    # An ASK needs a stable conversation identity to correlate its answer; a caller with none opts OUT
    # (include_ask=False) so ASKs are filtered IN THE QUERY (before the LIMIT), not rejected per-row
    # after — otherwise a batch of undeliverable ASKs would starve deliverable TELLs behind them.
    ask_clause = "" if include_ask else "AND p.speech_act IS DISTINCT FROM 'ask'"
    # Filter to ONE addressee IN THE QUERY, before the LIMIT — so a caller delivering for a specific
    # present recipient gets a batch of THAT recipient's notes, not a batch of some other recipient's
    # (or unaddressed) rows that the per-row check then discards, leaving eligible notes unfetched.
    addr_clause = ""
    if addressee is not None:
        params.append(addressee)
        addr_clause = f" AND p.addressee = ${len(params)}"
    # Exclude specific ids IN THE QUERY (before the limit) — a caller that skips some rows downstream
    # (e.g. a per-note delivery cooldown) passes them here so the limited batch is filled with OTHER
    # eligible rows instead of the same skipped ones every call (which would starve later notes).
    excl_clause = ""
    if exclude_ids:
        params.append([int(i) for i in exclude_ids])
        excl_clause = f" AND p.id <> ALL(${len(params)}::bigint[])"
    # T084: when NO specific addressee is requested ("deliver to whoever's reachable"), restrict the
    # batch to rows addressed to a recipient PRESENT RIGHT NOW — IN THE QUERY, before the LIMIT — so a
    # prefix of oldest rows addressed to ABSENT recipients can't fill the batch and starve deliverable
    # rows behind them (the per-row present_now check below would just discard that whole prefix,
    # fetching no eligible rows this cycle). Mirrors the addressee/ask/relate in-query filters. A
    # specific addressee already scopes the batch (addr_clause), so this only applies to the fan-out
    # path. An empty present set yields `= ANY('{}')` → no rows (nothing is deliverable anyway), while
    # the stale-lease sweep above still runs. Unaddressed rows (addressee defaults to '') are never
    # delivered by this path regardless (by_id.get('') is None → per-row skip), so excluding them from
    # the batch loses nothing.
    present_clause = ""
    if addressee is None:
        present_ids = [r.id for r in recipients.get_recipients() if r.present_now]
        params.append(present_ids)
        present_clause = f" AND p.addressee = ANY(${len(params)}::text[])"
    # T085: reclaim EXPIRED in-flight leases first — a dispatch cancelled/killed mid-send leaves its
    # row 'delivering'; revert those older than the lease back to 'pending' so they retry (and become
    # visible to the fetch below). The lease is generous (longer than any compose+send), so a
    # genuinely in-flight concurrent delivery is never stolen. Best-effort; never blocks dispatch.
    try:
        await pool.execute(
            "UPDATE symbol_pending_utterances SET status = 'pending', delivered_at = NULL "
            "WHERE status = 'delivering' "
            "AND delivered_at < NOW() - make_interval(secs => $1)",
            float(config.settings.pending_utterance_delivery_lease_seconds),
        )
    except Exception as e:
        log.debug("dispatch_pending: stale-lease sweep failed (non-fatal): %s", e)
    try:
        rows = await pool.fetch(
            f"""
            SELECT p.id, p.source, p.action_type, p.valence, p.predicted, p.actual, p.delta,
                   p.magnitude, p.relevance, p.addressee, p.text, p.substance, p.speech_act,
                   {ctx_sql},
                   {cv_sql}
            FROM symbol_pending_utterances p
            {join_sql}
            WHERE p.status = 'pending'
              AND p.speech_act IS DISTINCT FROM 'request_action'
              {relate_clause}
              {ask_clause}
              {addr_clause}
              {excl_clause}
              {present_clause}
            ORDER BY {order_sql}
            LIMIT $2
            """,
            *params,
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
        # Learned comms-value factor (neutral 1.0 with no/low history): amplifies keys whose
        # utterances land well, suppresses ones that get ignored (Phase 1 return-loop).
        cv = row.get("comms_value")
        comms_factor = 1.0 if cv is None else max(
            config.settings.pending_utterance_comms_value_min,
            min(config.settings.pending_utterance_comms_value_max, float(cv)))
        # Worth is speech-act-aware (slice 3b). A TELL is news → worth = magnitude×relevance ("is
        # this worth interrupting you with"). An ASK is a NEED, not news → its worth is the agent's
        # need (the uncertainty that raised it, floored at ask_delivery_worth), NOT magnitude (0 for
        # an ASK) and NOT interest-relevance (who can ANSWER is the deferred §6A directory, not a
        # worth term). Both are boosted by on-topic timing + the learned comms-value, then charged
        # the recipient's interrupt_cost. The branch is inert unless ASK rows exist.
        if row["speech_act"] == "ask":
            need = float(_row_substance(row).get("uncertainty") or 0.0)
            base_value = max(need, config.settings.ask_delivery_worth)
        else:
            base_value = float(row["magnitude"]) * float(row["relevance"])
        worth = base_value * boost * comms_factor - recipient.interrupt_cost
        if worth < threshold:
            continue  # not worth the interruption at this recipient's cost (even boosted)

        # Compose-at-delivery (2b): realise the stored plan into the message for THIS recipient
        # at THIS moment. Only for rows worth delivering; falls back to the stored candidate text.
        text = row["text"]
        if config.settings.pending_utterance_compose_at_delivery and llm is not None:
            text = await _compose_for_delivery(row, recipient, context, llm) or text

        utterance = {
            "id": row["id"], "text": text, "valence": row["valence"],
            "source": row["source"], "action_type": row["action_type"],
            "speech_act": row["speech_act"],   # so a host can reciprocate a delivered relate
            # The hydrated FACTS behind the note ("what to convey", not telemetry) — so a host can
            # THREAD the substance into a natural reply instead of surfacing the prebaked text blob.
            "substance": _row_substance(row),
            "magnitude": float(row["magnitude"]), "relevance": float(row["relevance"]),
            "ctx_sim": round(ctx_sim, 4) if ctx_sim is not None else None,
            "comms_value": round(comms_factor, 4),
            "worth": round(worth, 4), "addressee": addressee,
        }
        # CLAIM (T085): atomically LEASE the row BEFORE delivering — a compare-and-swap
        # pending→'delivering' in one statement. Both delivery lanes now route through here, so an
        # unclaimed read-then-deliver-then-mark would let a concurrent dispatch (or a retry after a
        # mark-failure) send the SAME utterance twice — duplicate outreach that also pollutes response
        # attribution + learned comms value. RETURNING id is NULL when the row is no longer 'pending'
        # (someone else already claimed it) → skip WITHOUT delivering. It is a LEASE, not a terminal
        # 'delivered', so an interrupted send (task cancellation / process death) is RECOVERABLE: the
        # row stays 'delivering' and the stale-lease sweep above reclaims it to 'pending' — never
        # permanently lost. Claim as late as possible (after the worth/present/compose gates).
        try:
            lease = await pool.fetchrow(
                "UPDATE symbol_pending_utterances "
                "SET status = 'delivering', delivered_at = NOW() "
                "WHERE id = $1 AND status = 'pending' RETURNING delivered_at",
                row["id"],
            )
        except Exception as e:
            log.warning("dispatch_pending: claim failed for #%s: %s", row["id"], e)
            continue
        if lease is None:
            continue  # lost the race — another dispatcher owns this utterance
        lease_ts = lease["delivered_at"]   # ownership token: our exact lease timestamp

        try:
            ok = await deliver(utterance, recipient)
        except Exception as e:
            # A normal delivery error → RELEASE the lease now so it retries promptly. NOTE: a
            # CancelledError is NOT caught here (it is not an Exception) — the lease is deliberately
            # left in place and the stale-lease sweep reclaims it, so a cancelled send is never
            # treated as terminally delivered (codex).
            log.warning("dispatch_pending: deliver raised for #%s: %s", row["id"], e)
            await _release_lease(pool, row["id"], lease_ts)
            continue
        if not ok:
            await _release_lease(pool, row["id"], lease_ts)   # channel refused → retry later
            continue
        # Delivered — commit the lease to terminal 'delivered', fenced to OUR lease token so an
        # expired dispatcher can't complete a row a later dispatch already reclaimed and re-leased.
        try:
            await pool.execute(
                "UPDATE symbol_pending_utterances "
                "SET status = 'delivered', delivered_at = NOW() "
                "WHERE id = $1 AND status = 'delivering' AND delivered_at = $2",
                row["id"], lease_ts,
            )
        except Exception as e:
            # Sent, but the terminal mark failed: the lease will expire and the row reverts to
            # 'pending' and MAY re-deliver. Rare (post-send DB failure); the lease bounds the window.
            log.warning("dispatch_pending: mark-delivered failed for #%s: %s", row["id"], e)
        delivered.append(utterance)
        await viz_emit("utterance.delivered", {
            "id": row["id"], "text": text, "addressee": addressee,
            "valence": row["valence"], "worth": utterance["worth"],
        })
        log.info("utterance.delivered #%s → %s (worth %.3f): %s",
                 row["id"], addressee, worth, text)

    return delivered
