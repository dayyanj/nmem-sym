# LLM-enriched drive→goal objectives (DRIVES_GOAL_LLM_ENRICH) — design

**Status:** APPROVED + DIRECTION SET 2026-09-07 (founder): **Q1 = RICHER grounding** (objectives +
entities + recent findings, curiosity.py-parity), **Q2 = reuse nmem-sym's existing vllm_backends**,
**Q3 = JSON-schema output**. Scope raised from "enrich phrasing, michelle keeps curiosity.py" to
**actually enable the native producer on michelle** (DRIVES_CREATE_GOALS is core; the graph_hypothesis
narrowness is a concern-source maturation issue, not a blocker — richer grounding makes it moot now).
Building. **Written:** 2026-09-07.
**Reference implementation:** michelle's `service/curiosity.py` (LLM-generates concrete,
verifiable goals).
**Validated need:** native-vs-bespoke sweep Test 2 — the native goal producer (`A5`,
`DRIVES_CREATE_GOALS`) emits a TEMPLATED objective (`"Satisfy {drive} drive: {reason}"`) that is
too vague for an actuator to act on; curiosity.py's LLM-written objectives ("What are the specific
terms of the Spwig AGPL license?") are what a research actuator actually needs.
**Blast radius:** `nmem-sym` — additive + **default-off**; reuses nmem-sym's EXISTING LLM path
(no new dependency).

## Background & context (read first, for independent review)

**The nmem family & the goal.** Three composable libs — **nmem** (memory tiers + skills),
**nmem-sym** (this repo: a symbol GRAPH with drives/goals/procedures/prediction), **nmem-act**
(actuation). They're being matured into a reusable `nmem-agent-core` so agents are thin
`data+adapters+config` shells. Guiding principle: **logic + LLM-enrichment live in the nmem libs,
toggled by flags — not forked into each bot.** `michelle-ai` (a Gemma-4 peer to Qwen-based DJ-AI,
with a computer-use web sandbox actuator) is the live proving ground.

**How native goals are produced today (`A5`).** When a drive's pressure festers on a specific
TARGETED concern, the arbiter (gated by `DRIVES_CREATE_GOALS`) turns that intent into a durable,
decomposable goal: `bridge._maybe_create_goal_from_intent(intent)` → `goals.create_goal_from_intent`,
which sets the objective from a template:
```python
objective = f"Satisfy {intent.drive_name} drive: {context.get('reason', intent.action)}"
```
Only targeted intents qualify (a concern with a `target.key`); the concern carries a
`description` / `activation` text (typically the summary of the curiosity signal that seeded it).

**What curiosity.py does (the reference).** michelle's bespoke producer skips concerns entirely and
asks her own LLM, grounded in her standing objectives + the entities in her world + her recent
findings, for "up to N specific, INDEPENDENTLY VERIFIABLE questions a web session could answer",
then creates `drive_intent` goals from them. That LLM step is the value we upstream.

**nmem-sym already calls LLMs.** Causal reasoning, the grounding judge, and utterance phrasing all
POST to `graph.vllm_backends[0]/chat/completions` (backends passed via `SymbolGraph(vllm_backends=…)`,
falling back to `config.settings.vllm_backends`), with `chat_template_kwargs.enable_thinking=False`
and optional JSON-schema `response_format`. Enrichment reuses this exact pattern — so, unlike the
nmem-act #3 work, **no injection is needed**: nmem-sym owns an LLM path already.

## Design
Gate a new setting `NMEM_SYM_DRIVES_GOAL_LLM_ENRICH` (default `False`). When on AND a backend is
configured, `_maybe_create_goal_from_intent` (bridge.py — it has `self._graph`, hence the backends)
builds an ENRICHED objective from the intent and passes it to `create_goal_from_intent` as an
override; otherwise the template stands (byte-identical when off / no backend / on failure).

- `create_goal_from_intent(pool, embedder, intent, *, objective: str | None = None)` — new optional
  param; when provided, it becomes the goal's objective (source_type/source_ref/priority unchanged,
  so dedup-per-concern and the drive linkage are preserved).
- Enrichment call: same `httpx` + `graph.vllm_backends` pattern as `_llm_judge_grounding`, small
  `max_tokens`, `enable_thinking=False`, short timeout; JSON-schema `response_format`
  (`{"objective": string}`) (Q3).
- **Richer grounding (Q1).** The prompt is grounded in FOUR things, curiosity.py-parity:
  1. the concern (drive_name + target `description`/`activation` + `context['reason']`) — the trigger;
  2. the agent's standing **objectives** and 3. its **world entities** — host-supplied via a light
     registration `bridge.set_goal_enrichment_context(objectives: str, world_entities: str)` (these
     are host identity, not in the graph); 4. **recent findings** — pulled by nmem-sym itself from the
     connected `self._memory` (a short recall over the entities), so the agent builds on what it
     already learned. Prompt (curiosity.py as reference): "Given this concern and who you are +
     what you've recently learned, produce ONE specific, INDEPENDENTLY-VERIFIABLE objective a
     research session could act on; concrete over abstract; no preamble."
- Fail-open: any error (LLM, context fetch) → fall back to the templated objective (never block goal
  creation). When the host never registered context, degrade to concern-only grounding.

## The concern-source picture (investigated 2026-09-07) — why richer grounding is the unlock
Curiosity signals feed concerns (`curiosity_concerns`), concerns bind drive pressure to a target,
and a targeted intent becomes a goal. So goal quality is bounded by concern quality. What emits
curiosity signals:
- **`graph_hypothesis`** (bridge.py:2417, autonomous) — one per stored hypothesis. michelle's are
  ALL "X and Y are similar but unconnected" (the similarity/path_bridge shape).
- **`question_seeded`** (bridge.py:2665) — host-driven (`hypothesize_for_query`), not autonomous.

Richer hypothesis SHAPES exist in the autonomous dreamstate cycle — mechanism, counterfactual,
abductive (dreamstate.py 630-685) — which would yield more world-directed hypotheses/curiosity. But
they need a **causal-edge-rich graph** to generate from, and michelle's is young (81 nodes, mostly
similarity edges), so today she only gets the similarity shape. So the concern-source **richens on
its own as her graph matures** (more findings → causal edges → mechanism/counterfactual fire); it is
not a disabled flag to flip, and not a reason to block.

**Richer grounding makes the narrowness moot NOW.** With Q1=richer, the concern is the TRIGGER and
the agent's world-context is what writes the goal: given "there's an unexplored connection involving
[Spwig]" PLUS michelle's standing objectives + world entities + recent findings, the LLM produces a
concrete, web-answerable objective ("What are the specific components Spwig's marketplace offers?").
So the native producer yields good goals even from a similarity-gap concern.

## Revised scope — enable the native producer on michelle
DRIVES_CREATE_GOALS is a core part of the system; we ENABLE it (not defer) and prove it on michelle,
with the aim of eventually retiring curiosity.py once native ≥ bespoke. Enabling requires (michelle
config): `CONCERNS_ENABLED` + `CURIOSITY_CONCERNS_ENABLED` + `DRIVES_CREATE_GOALS` + `DRIVES_GOAL_LLM_ENRICH`,
AND `CURIOSITY_CONCERN_MIN_COMPOSITE≈0.4` (her signals score 0.42-0.43, below the 0.5 default mirror
floor — otherwise nothing mirrors). curiosity.py stays running during a shadow window (tag native
goals by source_ref, compare quality/yield against curiosity's) before any retirement.

## Verification
1. **Unit (nmem-sym):** with `drives_goal_llm_enrich` on + a stubbed backend returning a concrete
   objective, `_maybe_create_goal_from_intent` creates a goal whose objective is the enriched string
   (not the template), source_type/source_ref intact; off / no-backend / LLM-error / malformed reply
   → templated objective, no raise (regression guard). Context registration feeds the prompt.
2. **Live shadow on michelle:** enable the chain (CONCERNS + CURIOSITY_CONCERNS + DRIVES_CREATE_GOALS
   + DRIVES_GOAL_LLM_ENRICH + mirror floor 0.4) with curiosity.py STILL running. Tag native goals by
   `source_ref->>'drive'` vs curiosity's empty source_ref. Confirm: (a) native goals actually get
   created (concerns mirror + intents fire); (b) their enriched objectives are concrete + web-answerable
   (eyeball + the pursuit achievement/verified-yield on native-tagged goals vs curiosity-tagged). If
   native ≥ bespoke over the window → plan curiosity.py retirement; else keep both and iterate the
   prompt/grounding. Guard: this DOES feed michelle's live actuator, so watch the first native goals
   before letting the loop run wide (small `DRIVES_CONCERN_MAX_PER_DRIVE` / low pursuit cap initially).

## Decisions (was: open questions) — resolved 2026-09-07
- **Q1 grounding = RICHER** (concern + objectives + entities + recent findings). See Design.
- **Q2 LLM source = reuse** nmem-sym's `graph.vllm_backends` httpx pattern (no new dep).
- **Q3 output = JSON-schema** `{"objective": str}`.
