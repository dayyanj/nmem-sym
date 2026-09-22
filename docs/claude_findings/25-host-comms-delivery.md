# 25 — nmem host: comms / delivery / social discharge (Round 4)

Files (nmem repo): [comms.py](../../../nmem/src/nmem/agent_core/comms.py) (`CommsLoop`),
[voice_sink.py](../../../nmem/src/nmem/agent_core/voice_sink.py), [host.py](../../../nmem/src/nmem/agent_core/host.py).
Sym side: [dispatch.py](../../src/nmem_sym/dispatch.py), [bridge.py](../../src/nmem_sym/bridge.py) (924-1049),
[recipients.py](../../src/nmem_sym/recipients.py).

**Gating:** the whole comms path is wired only when `communication_drive_enabled` OR `companion_mode` is
on AND a sink is supplied ([runtime.py:598](../../../nmem/src/nmem/agent_core/runtime.py#L598)) — both
default **off**. Proactive voice additionally needs `companion_outreach_enabled`. So on a default build
this path is inert; the findings below matter once the opt-in flags are set.

## Findings

### UNCLOSED LOOP — HIGH — the host bypasses sym's `dispatch` entirely; the worth-gate + social producer are dead
`CommsLoop` reads/writes `symbol_pending_utterances` with its **own SQL** and delivers via a host
`ChannelSink` ([comms.py:290-294](../../../nmem/src/nmem/agent_core/comms.py#L290)); `bridge.dispatch_pending_utterances`
has **0 callers repo-wide**. So everything `dispatch.py` enforces is skipped: the `present_now`
recipient check, `interrupt_cost`, `worth_threshold`, learned comms-value amplification,
compose-at-delivery, and the `record_social_interactions` relational hook. And `dispatch.py:133-134`
deliberately excludes `relate`/`request_action`, so the host path is the *only* way those rows ever
move. The two subsystems have **diverged**: the sym-blessed delivery pipeline (worth economics + social
producer) is dead code from the host's view. (Confirms R1 #19 with the mechanism.)

### LEARNING — HIGH — comms-value is trained but nothing on the host path reads it (open loop)
`record_comms_response` folds the outcome into the per-`(comms:source, action_type)` EWMA
([bridge.py:1017](../../src/nmem_sym/bridge.py#L1017)). Its **only** consumer is `dispatch.py:116-160`
(the `comms_value` factor) — dead from the host. `CommsLoop._select_pending` orders purely by
`relevance/magnitude/created_at` ([comms.py:294](../../../nmem/src/nmem/agent_core/comms.py#L294)), so
being ignored vs answered never changes *which* utterance is delivered next. The host trains a learning
signal it then never consults. (This nuances doc 23: `record_comms_response` IS called — the loop is
open on the *read* side, not the write side.)

### UNCLOSED LOOP — HIGH — recipients are never registered → `present_now` is structurally always false
No host call to any recipient-presence API (`recipients.py:81` `present_now` has no setter caller;
`register_requestor` at commitments.py is the unrelated authority API). So `dispatch.py:151`'s
`present_now` gate would drop every row. Moot only because dispatch is never called (above) — but it
means the sym delivery path *could not* deliver even if wired.

### BUG — MED — voice-delivered `communicate` ASK/TELL never discharges the drive
`on_intent` returns `0.0` after delivery, expecting a later `record_comms_response`
([comms.py:143](../../../nmem/src/nmem/agent_core/comms.py#L143)). But the voice callback is armed only
for `relate`: [voice_sink.py:133](../../../nmem/src/nmem/agent_core/voice_sink.py#L133)
`if ... action_type == "relate":`. So a business `communicate` ASK/TELL spoken to a human is marked
`delivered` and then **nothing calls `record_comms_response`** → the `communicate` drive pressure is
never relieved and re-fires every cooldown. Only voice `relate` (socialize lane) can close.

### UNCLOSED LOOP — MED (flag-gated) — relate reciprocation discharge is behind `companion_outreach_enabled` (default off)
Even when the voice reciprocation loop fires `record_comms_response` for a relate, the generic discharge
at [bridge.py:1026](../../src/nmem_sym/bridge.py#L1026) excludes relate, and the social-drive relief +
`last_reciprocated_at` stamp live only in `_integrate_relate_reciprocation`, gated at
[bridge.py:1045](../../src/nmem_sym/bridge.py#L1045) on `companion_outreach_enabled`. With the flag off,
a relate is delivered and marked answered but the social drive is **not** discharged.

### BUG — LOW — errors swallowed → silent non-discharge; L1 stale docstring
`on_intent` returns `0.0` on ANY exception ([comms.py:144](../../../nmem/src/nmem/agent_core/comms.py#L144))
and `record_comms_response` is try/swallowed — combined with the MED above, a delivery/bridge error looks
like "deferred discharge" while the drive is never relieved. Also `voice_sink.py:15-18` claims the
voice-reciprocation loop is "NOT yet built" — it **is** (host.py:447-458 + studio_server wiring); doc drift.

## Checked clean (verified)
- **`request_action` loop is closed**: delivered as a durable delegated task
  ([comms.py:186](../../../nmem/src/nmem/agent_core/comms.py#L186)), discharged on the terminal
  `TaskResult` via `on_task_complete` → `bridge.record_request_result`
  ([comms.py:230](../../../nmem/src/nmem/agent_core/comms.py#L230)); idempotent; un-delegatable requests
  marked `dropped` so they can't starve the queue. Gated on `delegation.enabled`.
- **Voice relate reciprocation (when `companion_outreach_enabled` on)** closes: delivered →
  `_remember_pending_relate` → addressee's next turn → `record_response` → `record_comms_response` →
  `_integrate_relate_reciprocation`, with addressee/listener guards preventing cross-person discharge.
