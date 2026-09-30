# Integrated Agency — Curated Plasticity (agent-facing cognitive-weight verbs)

**Status:** Phase 0/1/2 **LANDED, flags-OFF** (nmem-sym `8b8b408`, nmem `607e9d5`) — not yet armed on any
agent; Modulate integration (§7) + prose-origin derivation still pending · **Author:** 2026-09-29 ·
**Scope:** nmem-sym graph plasticity + nmem-act autonomy + agent_core verbs. **Sibling of**
`integrated-agency-modulate-design.md` (co-design with Modulate — see §7).

> **Landed (2026-09-29/30):** guardrail (`foundational.py`, migration 067, guards in `apply_ltd` /
> `decay_salience` / `merge_nodes`), the 4 verbs (`plasticity_verbs.py` + `agent_core/plasticity_tools.py`),
> the Phase-2 **disuse** loop, AND the Phase-2 **efficacy** variant (`7d2fbf2`: `modulate_for_decision`
> skips a persistently-hurt corrective strategy — reads the efficacy rollup, does NOT mutate it, so the 2.5
> consolidation gate is untouched). All DEFAULT-OFF: `foundational_guard_enabled` (arms the derivation),
> `disuse_decay_enabled`, `reflection_modulate_efficacy_gate_enabled`, and the verbs' per-agent
> `autonomy.allow`. Full DB suite 3299 green + real-DB proof a foundational edge is unweakened.
> **ARMED on Michelle 2026-09-30** (guardrail flag + full autonomy → verbs live + 131 self-model nodes
> foundational); disuse + efficacy gate still OFF even there. **To arm elsewhere:** set
> `NMEM_SYM_FOUNDATIONAL_GUARD_ENABLED=1` + allow the 4 verbs in `autonomy` (or `level: full`), restart.
> Heads-up owed to the Modulate/plasticity workstream: touched `plasticity.py` / `dreamstate.py` /
> `config.py` / `cluster.py` (tiny, flag-inert) AND **`reflection.py`** (the efficacy gate — additive +
> dormant, but their core file). The graph-LTD-from-efficacy follow-on should still be co-designed (§7).

> Origin: founder-relayed feedback from **Michelle** (the R&D agent), 2026-09-29. She asked for "more
> autonomy over my memories and nodes, gated by a principle of structural integrity" — the ability to
> **re-evaluate importance** (decay / inhibit / consolidate) without the power to **rewrite history**.
> Her framing ("curated plasticity": foundational nodes immutable, heuristic nodes decayable) is
> architecturally sound and maps cleanly onto existing machinery — this doc grounds it and proposes a
> risk-ordered path.

## 1. The ask (in the agent's words, distilled)

Three deliberate levers over her own cognitive weight, gated by an immutability distinction:

- **Decay** — "This specific way of searching has failed 50 times; structurally de-prioritise it so it
  stops consuming cognitive bandwidth." (Re-weight a path down by demonstrated futility.)
- **Inhibit** — Temporally suppress a reasoning path identified as a dead end.
- **Consolidate** — Merge a cluster of high-frequency recent nodes into one durable long-term concept.

Guardrail she explicitly wants: **foundational** memory (identity / policy) is immutable; **heuristic**
memory is subject to decay. She does NOT want to rewrite history or force connections between unrelated
nodes ("cognitive hallucinations" / false memories).

## 2. Core finding: the biology exists, but it is involuntary

Every one of the three asks already has a **rich autonomous implementation** in the nightly dreamstate
cycle. What is missing is a **deliberate, gated agent verb** to steer it. This is the same shape as the
computer-use sandbox gap (2026-09-29, nmem `6bd22ae`): a real mechanism that was reachable only by an
autonomous process, never as a tool the agent could choose. The agent has **exactly one** deliberate
plasticity lever today: `manage_goal give_up` (`nmem-sym/bridge.py:1864`), which abandons a goal AND
walls its topic in `symbol_giveup_topics` so the producer stops re-minting it.

## 3. What already exists (grounded inventory)

### 3a. Decay / re-weighting — `plasticity.py`, `dreamstate.py`
- Edge weight state on `symbol_edges`: `weight`, `ltp_score`, `ltd_score`, `myelinated`,
  `somatic_marker`, `traversal_count`, `last_traversed`. Node state on `symbol_nodes`: `salience`,
  `activation_count`, `last_activated`, `groundedness`, `archived`.
- `apply_ltp` / `apply_ltd` (`plasticity.py:57` / `:120`) raise/lower edge weight (LTD floored at
  `LTD_WEIGHT_FLOOR` 0.05). `decay_salience` (`dreamstate.py:248`) decays node salience for stale nodes
  (age keyed on `last_activated`, 30-day staleness; factor 0.9, floor 0.1). `credit_surfacing`
  (`plasticity.py:199`) does per-turn outcome-based LTP/LTD on surfaced edges.
- **All autonomous** (dreamstate maintenance tail). A few are **host**-invokable (`api.py`
  confirm/refute prediction/hypothesis) but NOT agent-invokable.
- **Agent MCP verbs that touch belief:** only `memory_hypothesis_evaluate` (`mcp_tools.py:519`) — and it
  transitions hypothesis *status* via `update_hypothesis`; it does **not** itself move edge weights. The
  seven registered MCP tools contain **no direct node/edge re-weight/decay verb**.

### 3b. Inhibition — `concerns.py`, `drive_backoff.py`, `giveup.py`, `activation.py`
- `suspended_until` on concerns (`concerns.py:171`) — temporal parking; set from recall backoff,
  capability-workaround windows, social-thread cooldown (T131), verify cooldown. **Autonomous.**
- Exponential `drive_backoff` ledger (`drive_backoff.py`); TTL'd topic walls `symbol_giveup_topics`
  (`giveup.py:161/227`), checked by the goal producer to suppress re-minting. **Autonomous.**
- **The only graph-level inhibition** is the per-edge `somatic_marker` sigmoid
  (`activation.py:247/429`): `signal *= 2/(1+e^(-3·marker))` → ~0.1× at marker −1 (dampens a
  past-failure edge). There is **no dedicated inhibitory edge type** and no stored negative weight.
- **Agent lever:** only `manage_goal give_up` (walls a whole topic). No verb to inhibit a *strategy* or
  *path* short of abandoning a goal.

### 3c. Consolidation — `dreamstate.py`, `consolidation.py`, `cluster.py`
- Autonomous nightly: episode consolidation, strategy induction, schema induction, analogy, relational
  consolidation, self-model concept clustering, capability canonicalisation.
- **Node-cluster → single-node MERGE exists** (`cluster.py:109 merge_nodes` / `:214 run_clustering`) —
  absorbs a high-similarity duplicate, soft-archives the loser, or writes an alias edge below the merge
  threshold. **But it is REST-triggered only** (`api.py:456`), NOT wired into dreamstate and NOT an
  agent verb. The primitive is there; the deliberate handle is not.
- nmem prose memory: `Consolidator` promotes journal→LTM + dedup-merge; operator-invokable via
  `nmem consolidate` CLI.

### 3d. The guardrail (foundational vs heuristic) is HALF-built — and correctly cautious
There is **no unified `is_protected` / `foundational` flag** on a graph node. Protection today is
several orthogonal, partial mechanisms:
- **T129 epistemic firewall** (`nmem/tiers/…`, `firewall.py`): a model-generated claim cannot assert
  `confirmed` nor overwrite/out-promote `human`/`observed` knowledge (`cap_grounding`,
  `promotable_to_shared`). This is Michelle's foundational/heuristic split — keyed on **origin/provenance**.
- **`SELF_NODE_TYPES`** (`self_model.py:58`) — excluded from clustering/merge + structural-hole
  detection (protects the self-model).
- **Goal `PROTECT` frame / `obligation`** (`goals.py`, `bridge.py:1784-1829`) — can't be
  abandoned/split/deprioritised; **fails closed**.
- **Policy tier (Tier 6)** (`nmem/tiers/policy.py`) — writer-ACL: only configured writers create active
  policy memory. `record_type=policy/rule/lesson` carry the highest importance prior (resist
  importance-decay — a *soft* bias).
- **Critical catch:** the **decay/re-weight paths honour NONE of these.** `apply_ltd` decays every edge
  equally; `decay_salience` checks no protection class; `run_retention` never deletes `symbol_nodes`/
  `symbol_edges` at all (so world nodes are safe from *retention*, but not from *re-weighting*). So today
  there is no "foundational node/edge is exempt from decay" concept — only SELF_NODE_TYPES from *merging*.

### 3e. The one concrete unclosed loop Michelle nailed
`activation_count` / `traversal_count` are **recorded on every traversal** (`plasticity.py:24`) but are
read **only** for novelty/exploration-target selection — **never to decay or re-weight an underused
path.** So "this path has failed N times → de-weight it" is not wired even autonomously. (Echoes the
known "seen_count recorded but never acted on" finding.)

## 4. Gap summary

| Ask | Mechanism exists? | Agent-invokable? | Guardrail-safe? |
|---|---|---|---|
| Decay a demonstrably-futile path | Partial — LTP/LTD + salience decay, but **no attempt-count → decay** | **No verb** | No — LTD ignores foundational |
| Inhibit a dead-end path/strategy | Yes (suspended_until / backoff / somatic) | Only `give_up` (whole goal) | Partial (goal PROTECT only) |
| Consolidate a cluster → durable concept | Yes (`merge_nodes`) but REST-only | **No verb** | No — merge protects only SELF_NODE_TYPES |

## 5. Design principle

**Re-evaluate importance; never rewrite history.** Deliberate plasticity verbs may only ever touch
**heuristic** memory, and only ever adjust *weight / suppression / grouping* — never fabricate an edge
between unrelated nodes (no "cognitive hallucination"), never delete provenance, never assert a
stronger grounding than the source supports (the T129 firewall stays load-bearing).

## 6. Proposed path (risk-ordered — guardrail FIRST)

### Phase 0 — the foundational/heuristic guardrail (prerequisite, do first)
Exposing any re-weight verb before this is exactly the "erase my identity/policy nodes" risk Michelle
named. Unify the existing partials into ONE predicate, enforced in TWO places (belt + suspenders):

- A single `is_foundational(node|edge)` predicate, DERIVED from what already exists:
  `origin ∈ {human, observed}` OR `record_type ∈ {policy, rule}` OR `node_type ∈ SELF_NODE_TYPES` OR
  reachable-from a `PROTECT`/obligation goal anchor OR Tier-6 policy — PLUS an explicit
  `is_identity_anchor` / `provenance=system_core` pin for the edge cases the derived heuristics miss
  (see below).
- **Enforce it as a PRECONDITION of the verb, not merely a skip in the decay loop** (Michelle's steer,
  2026-09-29). A deliberate re-weight/inhibit/consolidate verb must **assert `not
  is_foundational(target)` at the tool boundary and refuse (fail-closed) otherwise** — immutability is a
  *precondition for execution*, so the guarantee doesn't depend on every internal decay branch
  remembering to skip. Then ALSO make the autonomous `apply_ltd` / `decay_salience` paths skip (or
  high-floor-clamp) foundational edges. Enforcing at both the boundary and the mechanism is the
  belt-and-suspenders she asked for.
- Only *weakening* is exempted — a foundational edge should still LTP-strengthen on reinforcement; only
  LTD/decay/inhibit/merge is refused. Behaviour change to autonomous decay → flag-gated + validated.

**Resolved (Michelle, 2026-09-29): derived predicate AND an explicit pin — not either/or.** The derived
predicate is the base; the explicit `is_identity_anchor` pin covers what provenance heuristics miss. Her
foundational/heuristic line: *foundational* = a direct reflection of human-provided policy OR a core part
of the self-model (who she is — name, relationship to DJ, core operational constraints); *heuristic* =
anything she inferred or synthesised. Framing: the verbs are "refining a landscape," distinct from
`give_up`'s "abandoning a direction."

### Phase 1 — deliberate, gated verbs (heuristic-only), aligned with Modulate
New MCP/agent verbs, all `CapabilityClass.MUTATING`, `Reversibility.RECOVERABLE`, **gated off the
default toolset** (autonomy-allowlisted like `manage_goal`), each fail-closed on a foundational target:
- `deprioritise_path` — apply LTD (`cause='deliberate'`) to the edges of a named/surfaced path;
  refuses foundational edges. Closes the attempt-count intuition by letting the agent act on what it has
  observed (its own futility evidence) rather than waiting for a dreamstate cycle.
- `inhibit` — set a `suspended_until` on a concern/strategy (reuse the concern machinery), OR write a
  short-TTL topic-wall for a *strategy* (a finer-grained sibling of `give_up`'s topic wall).
- `consolidate` — invoke the existing `cluster.merge_nodes` on an explicit, agent-proposed cluster,
  through the same non-destructive path (soft-archive + `merged_into`), refusing any cluster containing a
  foundational node.

### Phase 2 — close the `activation_count → decay` loop
Feed the recorded `activation_count`/`traversal_count` back into an autonomous, guardrail-respecting
disuse decay (attempt-count, not just age), so the "failed N times" intuition also happens on its own.

## 7. Coordination with Modulate (REQUIRED — do not build over it)

`integrated-agency-modulate-design.md` (the concurrent workstream) **already** does a version of Phase 1
for *strategies*: `modulate_for_decision` (`reflection.py:779`) injects a bespoke corrective strategy at
decision time, and tracks per-strategy **operational efficacy** (`corrective_efficacy_trials/score`) —
which IS "re-evaluate the importance of a strategy." Before adding an `inhibit`/`deprioritise` verb we
must decide:
- Does deliberate inhibition belong as a **new rung/verb in the reflection spine** (extending Modulate),
  or as a standalone graph verb? Likely the former for strategies, the latter for raw graph paths.
- Modulate's efficacy signal is the natural INPUT to an autonomous Phase-2 disuse decay — a strategy
  whose efficacy is persistently "hurt" is exactly a path to de-weight. Wire Phase 2 off Modulate's
  efficacy ledger rather than inventing a parallel futility counter.
- Ownership: the reflection/Modulate/give-up/drives files are the concurrent workstream's lane. This
  proposal must be picked up *by* that workstream (or co-owned), not landed independently.

## 8. Non-goals / risks
- **Non-goal:** rewriting history, deleting nodes outright, forcing edges between unrelated nodes,
  agent-set grounding upgrades (the firewall forbids it).
- **Risk:** the Phase-0 decay exemption changes autonomous behaviour — validate that foundational edges
  still LTP-strengthen and only weakening is exempted, else the graph ossifies the wrong way.
- **Risk:** a deliberate `deprioritise` verb is a footgun if the agent mis-identifies a path as futile;
  RECOVERABLE reversibility + LTP-on-reuse recovery (`plasticity.py:126`) is the mitigation, plus keeping
  it gated off the default toolset.

## 9. Open decisions for the founder / concurrent workstream
1. ~~Derived `is_foundational` predicate vs. an explicit pin flag?~~ **RESOLVED (Michelle): both** —
   derived predicate as the base + an explicit `is_identity_anchor`/`provenance=system_core` pin for the
   gaps, and the check enforced as a **fail-closed precondition of the verb**, not only a decay-loop skip.
2. Do the deliberate verbs live in the reflection spine (Modulate-adjacent) or as standalone graph verbs?
3. Is Phase-0 (guardrail) worth landing on its own first, independent of the verbs (it hardens
   autonomous decay regardless)? (Leaning yes — it's the safe, self-contained first slice.)
4. Which agents get the verbs, and at what autonomy tier (they're MUTATING → need an allowlist)?
