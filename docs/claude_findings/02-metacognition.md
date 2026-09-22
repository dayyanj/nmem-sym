# 02 — Metacognition (control directives)

Files: [metacog.py](../../src/nmem_sym/metacog.py); bridge seams `control_recommendations`
([bridge.py:3958](../../src/nmem_sym/bridge.py#L3958)), `_arm_recommendations`
([bridge.py:4007](../../src/nmem_sym/bridge.py#L4007)), `_metacog_canary_sample`
([bridge.py:2497](../../src/nmem_sym/bridge.py#L2497)).

## How it works

`directive_for(pool, ctx, live_concerns)` computes a `ControlDirective` from live
self-state (uncertainty, concerns, etc.). `bind_directive(directive, actuators)` maps
it to host-consumable levers, restricted to the `actuators` the caller asks for. The
host (nmem) calls `mem.control_recommendations(context)` at a decision point; the
recommendation is applied to the LLM call.

> **R4 update:** the loop closes for `reasoning_effort` **only on Qwen backends**. The nmem backend maps
> `reasoning_effort` only for `family=="qwen"`; the Claude/Anthropic backend reads `thinking`/
> `thinking_budget` and ignores `reasoning_effort` entirely (R4-6, doc 26). So on a Claude/Opus
> deployment the sole wired metacog lever is a no-op — metacog is doubly inert (off by default *and*
> unactuated on Claude). The description below is the Qwen-path behaviour.

**Loop closes for `reasoning_effort`:** nmem `chat.py` requests only
`actuators=["reasoning_effort"]` ([chat.py:492](../../../nmem/src/nmem/agent_core/chat.py#L492)),
unpacks it ([chat.py:508](../../../nmem/src/nmem/agent_core/chat.py#L508)), and the
backend forwards it to the model ([backend.py:130-139](../../../nmem/src/nmem/agent_core/backend.py#L130)).
So high uncertainty → higher reasoning effort → different model behaviour. Genuinely
closed **when `metacog_enabled=1` and `metacog_recommend_mode=active`**.

## Findings

### UNCLOSED LOOP (MED) — the directive computes 5+ levers; the host consumes exactly one
`ControlDirective` carries `deliberation`, `decision_confidence`, `seek_corroboration`,
`invoke_specialist`, `action` (defer/…), and `bind_directive` can emit
`reasoning_effort`, `model_tier`, `retrieval`, `defer`
([bridge.py:2514](../../src/nmem_sym/bridge.py#L2514) requests the latter four in the
canary). But the **only production caller**, nmem `chat.py`, requests
`["reasoning_effort"]` and nothing else. Grep for `control_recommendations` consumers
across `nmem`, `nmem-companion`, `nmem-act` returns only `chat.py`. So
`model_tier`, `retrieval`, `defer`, `seek_corroboration`, `invoke_specialist` are
computed every decision point but **never actuated**. Since nmem agent_core is the *only*
host (nmem-sym never runs standalone — confirmed), and it requests only `reasoning_effort`,
these levers are a confirmed production dead-end, not "some other host might use them."
Either wire agent_core to consume them or drop them to stop paying to compute them.

### GATED-OFF BY DEFAULT (informational, not a bug)
`metacog_enabled=False` and `metacog_recommend_mode="off"` by default
([config.py:425-427](../../src/nmem_sym/config.py#L425)). In the default deployment the
whole subsystem is inert; `_metacog_canary_sample` in the tick loop **applies nothing
by design** — it computes the directive and logs it (change-deduped) to collect the
pressure→directive distribution for calibration ([bridge.py:2497-2535](../../src/nmem_sym/bridge.py#L2497)).
Do not mistake the canary log-only behaviour for a broken loop; the actuation path
(`control_recommendations`, mode `active`) is separate and real.

### OBSERVATION — `_arm_recommendations` is an eval-only (RCT) path
`metacog_eval_enabled` routes `control_recommendations` to `_arm_recommendations`,
which returns an audit record for an A/B arm. Explicitly "NEVER for production"
([config.py:431](../../src/nmem_sym/config.py#L431)). Behaviour is byte-identical to the
env-gated path when off. No defect; noted so the arm/audit shape isn't mistaken for
production logic.

## What I verified
- Only `chat.py` calls `control_recommendations` in the sibling repos (grep across
  `nmem/src`, `nmem-companion/src`, `nmem-act/src`).
- `chat.py` requests `["reasoning_effort"]` only; backend applies it.
- Canary (`_metacog_canary_sample`) has no actuation — logs + `viz_emit` only.
