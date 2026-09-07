# LLM-enriched drive→goal objectives (DRIVES_GOAL_LLM_ENRICH) — design

**Status:** design (build gated on founder review). **Written:** 2026-09-07.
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
  `max_tokens`, `enable_thinking=False`, short timeout; a JSON-schema `response_format`
  (`{"objective": string}`) to keep the output clean. Prompt (curiosity.py as reference): "Turn this
  drive concern into ONE specific, INDEPENDENTLY-VERIFIABLE objective an actuator can act on;
  concrete over abstract; no preamble", grounded in `drive_name` + the target's `description`/
  `activation` + `context['reason']`.
- Fail-open: any error → fall back to the templated objective (never block goal creation).

## Honest scope (what this does and does NOT fix)
DRIVES_GOAL_LLM_ENRICH improves the **objective phrasing** derived from whatever concern fires — it
does NOT change **which** concerns fire. Test 2 found michelle's only curiosity signals are
`graph_hypothesis` (about her OWN graph topology), so even enriched, her native goals would be about
graph structure — still a category mismatch for her WEB actuator. Therefore:
- This is the generic capability that makes the native producer viable **for any agent whose
  concerns are world-directed** (entity-unknowns, conflicts) — the cross-agent payoff.
- **michelle KEEPS curiosity.py**; we do NOT enable `DRIVES_CREATE_GOALS` on her live pursuit loop
  (it would spawn web-mismatched pursuits that pollute her store — the Test 2 category error stands).
- michelle's eventual migration OFF curiosity.py is gated on a separate item: why she emits only
  graph-topology curiosity signals, not world-curiosity (Test 2 side-finding).

So #4 is "build + prove the generic enrichment; validate offline," not a live bespoke→native swap
like #3.

## Verification
1. **Unit (nmem-sym):** with `drives_goal_llm_enrich` on and a stubbed backend returning a concrete
   objective, `_maybe_create_goal_from_intent` creates a goal whose objective is the enriched string
   (not the template), with source_type/source_ref intact; off / no-backend / LLM-error → templated
   objective (regression guard). A malformed LLM reply → fall back, no raise.
2. **Offline quality (michelle machinery, NOT her live loop):** feed a few sample intents — one from
   a real `graph_hypothesis` concern AND one from a synthesized WORLD concern (e.g. an entity-unknown
   about Spwig) — through enrichment; eyeball enriched vs templated. Expect the world concern to
   yield a concrete, web-answerable objective on par with curiosity.py; the graph_hypothesis one to
   remain graph-about (illustrating the scope note). No goals fed to a live actuator.

## Open questions for review
- **Q1 — Grounding richness:** enrich from the CONCERN only (drive + target description/activation +
  reason — self-contained in nmem-sym), or also pull the agent's standing objectives + recent
  findings + world entities (richer, closer to curiosity.py) which would require the host to feed
  that context in? *Lean: concern-only first (the target text already carries the seed); add an
  optional host-supplied context later if quality needs it.*
- **Q2 — LLM source:** reuse nmem-sym's `graph.vllm_backends` httpx pattern (consistent with
  prediction/grounding; no new dep) vs a small injected callable like nmem-act's `reflect`. *Lean:
  reuse the existing pattern — nmem-sym already owns LLM access, so injection would be gratuitous
  here (the opposite of #3, where nmem-act owned none).*
- **Q3 — Output contract:** JSON-schema `response_format {"objective": str}` (clean, matches the
  grounding-judge style) vs plain-text first line. *Lean: JSON-schema — nmem-sym already uses it and
  it avoids preamble/markdown drift.*
