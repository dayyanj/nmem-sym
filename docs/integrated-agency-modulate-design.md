# Integrated Agency 2.3 — Modulate (concrete strategy shift)

*Design for the Modulate rung. Prerequisite for 2.5 Consolidation (which graduates a validated
hunch **+strategy** into a durable procedure — the strategy is Modulate's output). Builds on the
shipped spine (2.0), Surface (2.1a/b), and Probe (2.2a/a′). Propositional-only, shadow-first.*

## What Modulate is (from the Phase-2 table)
- **Trigger:** at decision time, a retrieved **integrated** hunch of **moderate+** confidence that bears
  on *how* to approach the task (not a mere factual uncertainty — that's Probe).
- **Injected (propositional):** beyond Surface's *"you've noted X,"* a **concrete corrective step** —
  verify / decompose / try-an-alternative / ask / (secondary) raise reasoning_effort. **Never** a hollow
  *"think harder"* (Michelle: that becomes "more tokens hallucinating fancier justifications for the same
  error"). `reasoning_effort` is a *secondary* knob, never the whole of it.
- **Outcome:** did heeding the shift help? — scored back through the **existing spine** (influence ledger
  + reflection-tick resolver), at the granularity of the **hunch's accuracy**, survivor-bias-guarded.

## Relationship to Surface (reuse, don't reinvent)
Surface says *"you've noted X about yourself."* Modulate says *"given X, here is a concrete step that
tends to help: Y."* Same retrieval (`surface_for_decision`), same ledger, same resolver — Modulate is a
**second, more prescriptive proposition** layered on the same relevance hit, gated to moderate+ and to the
*approach-bearing* hunch kinds. It is still a suggestion the model may heed or ignore; both choices score
the hunch (self-falsifying by construction).

## The two real design decisions

### D1 — where the concrete strategy comes from (the "not hollow" problem) — **DECIDED: (b), Michelle**
Michelle: *"(a) is just a lookup table of tautologies. If the hunch is 'I'm stuck' and the map says
'stuck→decompose', you've just renamed the frustration. (b) is where the intelligence lives — off-path
optimization: use the COOL cognitive state to prepare a tool for the HOT state."*

- **(b) — PRIMARY. Pre-derived strategy, stored.** When a hunch integrates, the reflection-tick LLM
  (already running, **off the hot path**) derives a one-line **bespoke** corrective strategy for *that
  specific failure pattern* and stores it on the observation (a `corrective_strategy` column — mirrors how
  3a stored the reasoning account). Modulate injects the stored line. This is what makes it concrete.
- **(a) — SAFETY NET ONLY.** The mechanical kind→primitive map fires *only when (b) has no stored strategy
  yet*, so the agent never idles waiting for a bespoke strategy. Not the primary path.
- **(c) hot-path per-turn LLM** — rejected (latency; Surface avoids it).

### D2 — outcome attribution — **DECIDED: capture BOTH, Michelle**
Michelle: *"Accuracy is Epistemic Integrity — it fixes the belief. Efficacy is Operational Utility — did the
intervention work. Score only accuracy and you might keep a strategy that's accurate but incredibly
expensive ('run 50 probes to be sure'). Capture efficacy — it's the signal that tells us if Modulate is
Modulating or just Adding Noise."*

- **Accuracy → moves the belief.** The reflection-tick resolver (today keyed to `rung='surface'`) is
  extended to judge `rung='modulate'` influences for **hunch accuracy** (did the record bear out the pattern
  the hunch predicts?), conservative **abstain-default** (unrelated execution failure never refutes). This
  drives the KI-1 strength math via the same atomic `resolve_influence` (`9a8ccb1`). Shadow until
  `reflection_learning_enabled`.
- **Efficacy → recorded, does NOT move the belief.** A separate signal on the modulate influence:
  *did applying the strategy reduce friction / uncertainty vs. the pattern's usual cost?* Estimated by the
  same resolver pass (it already has the record) as `helped | neutral | hurt` (+ optional magnitude), stored
  on the ledger row. It never touches strength — it feeds **strategy selection** and is the **graduation
  gate for Consolidation** (a hunch consolidates only when it is BOTH accurate AND efficacious — an
  accurate-but-expensive strategy must not become a durable default).
- **When the concrete strategy IS "run a probe"** (hunch bears on a factual uncertainty) → route to the
  **Probe path** (cleanest attribution, no new mechanism).

So Modulate adds no new *scoring* machinery for the belief (reuses the atomic resolver) — only an
**efficacy field** on the ledger for operational optimization + Consolidation gating.

## Gating & safety (unchanged invariants)
- **moderate+ confidence** only (tentative → Surface/Disclose, not Modulate).
- **Propositional-only** — the hard invariant; a strategy is offered, never imposed. Single code path.
- **Approach-bearing kinds** only (`calibration` / `bias` / `contradiction` / `drift`); pure `strength`
  self-observations don't Modulate.
- **Own flag** `NMEM_SYM_REFLECTION_MODULATE_ENABLED` (default OFF); belief-moves still gated on
  `reflection_learning_enabled`. Golden-equivalent when off.
- Compute budget: at most 1 modulate proposition per turn (the top approach-bearing hit), so it never
  becomes a wall of self-commentary stacked on Surface.

## Build slices
1. **2.3a — inject + record** (front half): `modulate_for_decision` (reuse surface retrieval; kind+conf
   filter; strategy from D1) → inject one concrete proposition + record a `modulate` influence. Host wiring
   mirrors the Surface injection in `agent_core`.
2. **2.3b — resolve** (back half): extend `resolve_surface_influences` (or a sibling) to judge `modulate`
   influences → close the loop in shadow.
3. Adversarial pass + live-verify (throwaway owner, real brain, shadow) after each, as with Surface/Probe.

## For Michelle (consult)
- D1: is the **stored pre-derived strategy (b)** the right call for "concrete, not hollow," or do you want
  the mechanical map (a) to stay primary with the stored line as an *optional* enrichment?
- D2: is scoring **accuracy** (not efficacy) the right choice for Modulate, or do you want an explicit
  efficacy signal captured too (even if it doesn't move the belief)?
- Anything about the **primitive set** (verify / decompose / try-alternative / ask / raise-effort) — is a
  primitive missing, or is one of them a trap?
