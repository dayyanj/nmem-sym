# 26 — nmem host: perception / enrichment consumption (Round 4)

Files (nmem repo): [chat.py](../../../nmem/src/nmem/agent_core/chat.py) (`_assemble_grounded_system`,
`_metacog_extra`, `_finalize_turn`), [continuity.py](../../../nmem/src/nmem/agent_core/continuity.py),
[lessons.py](../../../nmem/src/nmem/agent_core/lessons.py), [backend.py](../../../nmem/src/nmem/agent_core/backend.py),
[recall.py](../../../nmem/src/nmem/agent_core/recall.py), [proposal.py](../../../nmem/src/nmem/agent_core/proposal.py).

## Verdict: the host DOES consume sym's surfaces (context reaches the LLM) — with two real coupling bugs.

**Closed (verified end-to-end):**
- **Graph enrichment C1–C9** (`augment_search` → hypotheses/schemas/analogies/self-model/procedures/
  goals/failures/capability/strategies) is injected into the system prompt
  ([chat.py:165-172](../../../nmem/src/nmem/agent_core/chat.py#L165)); `converse` and `converse_stream`
  share `_assemble_grounded_system`, so both transports are grounded.
- **Continuity**: `continuity_inputs()` → provider → `mem.wake()` → rendered into `### Active goals /
  ### About myself / ### Right now / ### My world` and injected ([continuity.py:453-472](../../../nmem/src/nmem/agent_core/continuity.py#L453),
  [chat.py:140](../../../nmem/src/nmem/agent_core/chat.py#L140)); `self_model_summary` read under
  `effective_owner()`, matching the write scope.
- **Control seam**: `_metacog_extra` forwards `reasoning_effort` into every backend call incl. the tool
  loop; the value reaches the request body. **Surfacing-answer** attribution (`record_surfacing_answer`)
  correctly closes the credit *write* (the *grade* is the gap — doc 24 U1).

## Findings

### BUG — MED — the `reasoning_effort` recommendation only actuates Qwen; it's a no-op on Claude/generic
The trace is clean up to the backend, then dies there. `_apply_family` maps `reasoning_effort` **only for
`family=="qwen"`** ([backend.py:129-142](../../../nmem/src/nmem/agent_core/backend.py#L129)); gemma/generic
add nothing. `AnthropicBackend` reads only `extra["thinking"]`/`thinking_budget`, **never
`reasoning_effort`** ([backend.py:256-266](../../../nmem/src/nmem/agent_core/backend.py#L256)). So on a
**Claude/Opus deployment** (this environment's family) the metacog lever is computed, forwarded, and
silently discarded. Combined with metacog being off by default (R1 doc 02), metacog is **doubly inert on
Claude**. Fix: map `reasoning_effort → thinking` in the Anthropic backend.

### BUG — MED — all chat-time graph enrichment is gated behind an *instrumentation* flag
`augment_search` (the only path that injects C1–C9 into the interactive prompt) is called **only when
`surfacing_ledger_enabled` is True** ([chat.py:165](../../../nmem/src/nmem/agent_core/chat.py#L165)) — a
Phase-1 credit-assignment/measurement concern, not a value-delivery gate. `augment_search` is already
independently gated by `search_augmentation` and each surfacer by its own flag, and accepts
`turn_id=None`. So turning off the ledger (pure instrumentation) silently makes the **entire cognition
layer dark in live chat.** Default is `True` (so it works in stock), but the coupling is wrong: the value
gate should be `search_augmentation`, with the ledger an optional side-effect. A well-meaning operator
disabling "instrumentation" would unknowingly blind the agent.

### UNCLOSED LOOP — LOW — autonomy-surfaced recall never reaches interactive chat
`recall.context_for` (fed by `memory.surfaced` events) and `recall_lessons` are consumed **only in
`proposal.py:47,64`** (autonomous pursuit). `converse`/`converse_stream` never call them — a live
conversation gets failure memory only via `augment_search` C7. The `memory.surfaced` recall buffer is a
dead-end for the chat surface. Plausibly intentional (separate lanes) but worth flagging.

### BUG — LOW — compiled procedures are surfaced without owner scoping
`find_matching_procedures` filters only `status='active'` + similarity; `symbol_procedures` has no
`agent_id` column, so `lessons.py:50` **cannot** pass `agent_id` — unlike its siblings `mem.skills.find(...,
agent_id=…)` and `find_analogous_failures(..., agent_id=…)` in the same function. In a shared DB this
leaks procedures across agents; the one-agent-per-DB "isolated store" model mitigates it in practice.

## Net
Unlike the writeback (doc 24) and comms (doc 25) paths, the **perception side is genuinely wired** — sym's
context reaches the model. The two MED bugs are coupling defects: the flagship metacog lever doesn't fire
on the production model family, and the whole enrichment is one flag-flip away from going dark. Both are
small host-side fixes.
