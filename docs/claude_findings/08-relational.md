# 08 — Relational subsystem

Files: [relationships.py](../../src/nmem_sym/relationships.py),
[relational_producers.py](../../src/nmem_sym/relational_producers.py),
[relational_consolidator.py](../../src/nmem_sym/relational_consolidator.py),
[relational_surface.py](../../src/nmem_sym/relational_surface.py),
[relational_eval.py](../../src/nmem_sym/relational_eval.py),
[relational_budget.py](../../src/nmem_sym/relational_budget.py),
[recipients.py](../../src/nmem_sym/recipients.py), [pending.py](../../src/nmem_sym/pending.py),
[dispatch.py](../../src/nmem_sym/dispatch.py), [attunement.py](../../src/nmem_sym/attunement.py),
[interaction_events.py](../../src/nmem_sym/interaction_events.py).

## Two independent lanes (different default gating)

1. **Relational self** (`interaction_events` → `relational_consolidator` → `symbol_relational_edges`
   → `relational_surface`): **on by default** (`relational_self_enabled=True`,
   `relational_surfacing_mode="active"`). Six producers: engagement, obligation, conflict, social,
   approval, delegation.
2. **Companion lane** (`relationships.py` rows, `open_threads`, `relate` utterances,
   `relational_budget`, `attunement`): **off by default** (`companion_mode=False`, plus
   `companion_outreach_enabled`/`companion_attunement_enabled` also off).

**Producer liveness (verified by grep for real callers):** engagement **alive**
([dreamstate.py:776](../../src/nmem_sym/dreamstate.py#L776)), obligation **alive**
([bridge.py:3054](../../src/nmem_sym/bridge.py#L3054)), conflict **alive**
([bridge.py:3288](../../src/nmem_sym/bridge.py#L3288) via `_do_reconcile`). Social, approval,
delegation **dead** — below.

## Findings

### BUG — HIGH — the deference producer is never invoked; its consumer runs on stranger defaults forever
`record_approval_interaction` ([bridge.py:3101](../../src/nmem_sym/bridge.py#L3101)) has **no caller
anywhere** (verified: grep across all four repos returns only the def, its own except-log, and a
docstring saying "a HOST wires it"). So no `self_defers_to` interaction-events are ever written and
no deference edge grounds. The live consumer —
[nmem obligation_extraction.py:207](../../../nmem/src/nmem/agent_core/obligation_extraction.py#L207)
— computes `lift = _deference_span() * (d.strength * max(0, d.valence))`, but `deference_for` always
returns `_NO_DEFERENCE` (`grounded=False`) → `return True, base`. The authority-weighted-obligation
feature computes the **stranger** value on every call; the "I defer more to people I've deferred to
before" behaviour never activates.

### BUG / UNCLOSED — MED — the whole pending-utterance *delivery* path has no host caller in these repos
`SymbolBridge.dispatch_pending_utterances` → `dispatch.dispatch_pending` has **zero callers** across
`nmem`, `nmem-act`, `nmem-companion` (verified). The shipped host delivers utterances via
[nmem comms.py](../../../nmem/src/nmem/agent_core/comms.py) instead, which records **no**
interaction-event. Two consequences:
- the `social` producer (`_record_social_interactions`, [bridge.py:946](../../src/nmem_sym/bridge.py#L946))
  fires *only* inside `dispatch_pending_utterances`, so `self_relates_to` never accrues evidence; **and**
- `dispatch.py:133-134` explicitly excludes `relate`/`request_action` rows, so even if dispatch ran,
  the companion's own outreach wouldn't feed the social edge.
So the entire worth-gated, compose-at-delivery dispatch machinery (dispatch.py) is dormant.
**nmem-sym always runs behind the nmem agent_core host and never standalone (confirmed), and that
host delivers via `comms.py`, not `dispatch_pending`** — so this is a confirmed production dead path,
not a "maybe another host wires it" caveat. Either delete dispatch.py's delivery path or route
agent_core's comms delivery through it (the latter would also revive the `social` producer).

### UNCLOSED LOOP — MED — delegation producer written but never fed
`record_delegation_outcome` ([bridge.py:3250](../../src/nmem_sym/bridge.py#L3250)) has no caller
(only a test + docstring; `nmem/cognitive.py record_delegation` is an unrelated déjà-vu mechanism
that never calls the bridge). So `self_collaborates_with` edges never form, and their only consumer
— the narrative rollup "collaborating with {items}" ([relational_surface.py:498](../../src/nmem_sym/relational_surface.py#L498))
— never renders.

### UNCLOSED LOOP — MED — the non-ecological edge repair sweep never runs in production
`sweep_non_ecological_edges` ([relational_consolidator.py:526](../../src/nmem_sym/relational_consolidator.py#L526))
has callers only in tests. `dreamstate.py` schedules the engagement producer, `consolidate`, and
`decay_relational_edges` (lines 776/784/794) but **not** the sweep. The write-time filter
(`is_ecological_counterpart`) blocks *new* task/goal edges masquerading as relationships, but the
one-time repair for pre-existing masquerading edges (the documented michelle case — "half the top
grounded relationships were her own task descriptions") is never applied. Either schedule it once or
remove it.

### UNCLOSED LOOP — LOW — `relational_edges_for_owner` is a dead read API
[relational_consolidator.py:492](../../src/nmem_sym/relational_consolidator.py#L492) — "For future
consumers" — has no consumer anywhere (not even tests). Harmless unconsumed export.

## Learning-closure — mixed: the *ecological* path closes, the *people* axes dead-end

- **CLOSED (engagement → attention):** `_apply_relational_attention`
  ([bridge.py:7509](../../src/nmem_sym/bridge.py#L7509)) → `relational_surface.select_attended`
  focuses the C1–C10 enrichment surfacers on the boosted attended set (default
  `relational_surfacing_mode="active"`). Real, though narrow — it does not alter factual recall
  (`format_context`) and only engages when `len(activated_nodes) > attend_k`. Fed by the live
  engagement + conflict producers.
- **CLOSED (narrative):** `relational_self_prose`/`_narrative` → continuity "### My world"
  ([nmem continuity.py:467](../../../nmem/src/nmem/agent_core/continuity.py#L467)).
- **CLOSED but gated OFF:** `attunement.whether_now` scales outreach worth in `_maybe_mint_relate`
  ([bridge.py:6417](../../src/nmem_sym/bridge.py#L6417)) with outcome-grounded `learn_brake_efficacy`
  — inert unless `companion_attunement_enabled` (default off).
- **DEAD-ENDS:** `self_defers_to` (B1), `self_relates_to` (B2), `self_collaborates_with` (U2). The
  `relational_eval.py` A/B and novelty-budget reports are read-only diagnostics with no scheduled
  caller — nothing acts on their verdicts automatically.

**Net:** the relational self changes behaviour **only** via the ecological engagement→attention boost
and the narrative snapshot. The axes about *people* (deference, relating, collaboration) dead-end in
tables because their producers are unwired in the nmem agent_core host — and since that is the *only*
host (never standalone), these are confirmed production dead-ends. This corroborates the prior
"relational lane starved" note but locates the starvation precisely at the **producer** call-sites
(`record_approval_interaction` / `record_delegation_outcome` / social via a dispatch path agent_core
never calls), not the consumers. **The fix is host-side wiring in nmem agent_core**, not nmem-sym.

## What I verified
- `record_approval_interaction`, `record_delegation_outcome`, `dispatch_pending`,
  `sweep_non_ecological_edges` — all confirmed **zero production callers** by grep across the four repos.
- Live producers (engagement/obligation/conflict) confirmed wired at the cited call-sites.
