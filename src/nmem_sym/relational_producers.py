"""Producer mappers → interaction-events (relational self, Step 1).

Each mapper is a PURE function from a producer's outcome to the keyword arguments
for ``interaction_events.record_interaction_event`` (or ``None`` to skip). Keeping
the mapping pure means producers stay thin adapters and the (counterpart, role,
domain, outcome, valence) attribution is unit-testable without a live bridge or
database — which is where codex told us the real risk lives (fabricating a
relationship the evidence does not support).

First producer: the **obligation ledger**. A fulfilled / missed / breached
obligation is a durable interaction with a *real* counterpart — the requestor —
and a clean outcome, which episodes structurally lack. See
``_design/relational-self-design.md`` §5.
"""
from __future__ import annotations

# Signed affective weight per obligation transition. Feeds the somatic marker on
# the derived relationship edge downstream (a fulfilled commitment warms the
# relationship; a breach cools it). Late fulfilment is a muted positive.
_OBLIGATION_VALENCE_ONTIME = 0.6
_OBLIGATION_VALENCE_LATE = 0.2
_OBLIGATION_VALENCE = {
    "fulfilled": _OBLIGATION_VALENCE_ONTIME,   # overridden to LATE when late=True
    "missed": -0.3,
    "breached": -0.6,
}


def obligation_event_kwargs(
    *,
    obligation_id: int,
    requester_id: int,
    requestor_name: str,
    kind: str,
    late: bool = False,
    owner_agent: str = "",
    created_epoch: int = 0,
    deadline_epoch: int = 0,
    occurred_at: object | None = None,
) -> dict | None:
    """Map one obligation lifecycle transition to interaction-event kwargs.

    ``kind`` is ``fulfilled | missed | breached`` (the ``ObligationEvent`` kinds).
    Returns ``None`` for any other kind so an unrecognised transition is skipped,
    not mis-recorded.

    **Event-key composition (codex step-1 review #2, #3).** The ledger's integer
    obligation id is only unique *within one ledger between restarts* — it resets
    to 1 when the ledger is empty, and the interaction table is global. So the key
    is composed from fields that survive persistence and disambiguate reuse:

        obligation:{owner}:{id}:{created_epoch}:{deadline_epoch}:{kind}

    - ``owner`` separates independent agents sharing the table;
    - ``created_epoch`` (the obligation's creation time) distinguishes a *new*
      obligation that reused an integer id after a restart from the original;
    - ``deadline_epoch`` distinguishes a renegotiated deadline's second ``missed``
      from the first (same id, same kind, different deadline cycle);
    - a genuine ``missed → fulfilled(late)`` progression still yields two events
      (different ``kind``), while re-emitting the *same* transition stays idempotent
      because every component is identical.

    Distinctions codex insisted we keep (design §4): this records the *observed
    outcome* of a commitment (our reliability toward the requestor), NOT the
    requestor's declared authority and NOT their trust in us. ``role='obligor'``
    names the self's role; ``counterpart_type='agent'`` is a pragmatic default for
    a requestor, refined once the counterpart is linked to a graph node.
    """
    if kind not in _OBLIGATION_VALENCE:
        return None
    valence = _OBLIGATION_VALENCE[kind]
    if kind == "fulfilled" and late:
        valence = _OBLIGATION_VALENCE_LATE
    # Namespaced fallback (codex #6): 'requestor#{id}' can't be mistaken for — nor
    # collide with — a real requestor name used as a counterpart identity.
    counterpart = requestor_name or f"requestor#{requester_id}"
    event_id = (
        f"obligation:{owner_agent or ''}:{obligation_id}"
        f":{int(created_epoch)}:{int(deadline_epoch)}:{kind}"
    )
    return {
        "event_id": event_id,
        "owner_agent": owner_agent or "",
        "counterpart_ref": counterpart,
        "counterpart_type": "agent",
        "role": "obligor",
        "outcome": kind,
        "domain": "",                    # obligation descriptions aren't domain-scoped yet (design §10.4)
        "valence": valence,
        "source_kind": "obligation",
        "occurred_at": occurred_at,
        "source_ref": {
            "obligation_id": obligation_id,
            "requester_id": requester_id,
            "late": bool(late),
        },
    }
