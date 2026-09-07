# Graph-hole bridging — the internal home for graph_hypothesis signals (#5) — design

**Status:** design (build gated on founder review). **Written:** 2026-09-07.
**Validated need:** native-vs-bespoke sweep Test 2 — michelle's only autonomous curiosity is
`graph_hypothesis` ("[X] and [Y] are similar but unconnected"). Those are observations about her OWN
graph topology; firing a WEB actuator at them is a category error. They want an INTERNAL action.
**Blast radius:** `nmem-sym` — additive + **default-off**; reuses existing hole detection + edge
upsert + the vllm_backends LLM path (no new dep).

## Background & context (read first, for independent review)

**The nmem family & goal.** nmem (memory) / **nmem-sym** (this repo: a symbol GRAPH — nodes, edges,
drives, goals, prediction, a "dreamstate" sleep-consolidation cycle) / nmem-act (actuation). Being
matured into a reusable `nmem-agent-core`; logic lives in the libs, toggled by flags. `michelle-ai`
(Gemma-4 peer to DJ-AI, computer-use web sandbox actuator) is the live proving ground.

**The gap.** In the dreamstate cycle, `detect_structural_holes` samples the graph for pairs of nodes
that are semantically similar (embedding cosine in [0.5, 0.90)) but have NO edge between them — a
"structural hole". `_hypothesize_holes` turns each into a hypothesis "[A] and [B] have 0.82 semantic
similarity but no graph connection", which the bridge emits as a `graph_hypothesis` curiosity signal.
**But nothing ever bridges the hole** — no edge is created. So:
- the same holes are re-detected and re-emitted every cycle (repetitive, low-value curiosity — the
  Test 2 finding), and
- the graph stays fragmented. Fragmentation STARVES the richer hypothesis shapes
  (mechanism/counterfactual/abductive in dreamstate 630-685) which need a causal-edge-rich graph —
  the very thing that would give michelle world-directed curiosity (see the #4 concern-source note).

So bridging holes is a virtuous loop: resolve the repetitive signal AND grow graph connectivity →
richer hypotheses → richer concerns → better native goals (#4).

## Design — a dreamstate "bridge structural holes" consolidation step
Add a flag-gated step (`NMEM_SYM_DREAMSTATE_BRIDGE_HOLES`, default False) that, after hole detection,
takes the top-K holes and — for each — asks the LLM whether the pair is GENUINELY related and, if so,
with what relation; an affirmed pair gets an edge via the existing `upsert_edge`. This is michelle's
INTERNAL actuator for graph_hypothesis signals: she self-organizes her graph during "sleep" instead
of (only) web-pursuing the gap.

- **LLM judge, not auto-bridge.** Semantic similarity ≠ a real relation; auto-linking every 0.5-0.9
  pair would pollute the graph with spurious edges and degrade its meaning. Reuse the `vllm_backends`
  httpx pattern (as `_llm_judge_grounding` / #4 enrichment), JSON-schema out
  `{"related": bool, "edge_type": string, "confidence": number}`. Only `related=true` creates an edge.
  Bounded cost: top-K holes/cycle (K small, e.g. 5).
- **Edge creation:** `upsert_edge(pool, id_a, id_b, edge_type=<judged>, confidence=<judged×similarity>,
  source_ltm_id=<sentinel>, metadata={"source":"dreamstate:hole_bridge","similarity":…})`. Inferred,
  so it lands at low `groundedness` (upsert sets 1) — honest provenance; observation can reinforce it
  later via the normal edge-upsert path. (Detail: `upsert_edge` stamps `source_ref.tier="ltm"`; a hole
  has no LTM row — either pass a sentinel id or widen `upsert_edge` with a `source_tier` param. Resolve
  in build.)
- **Self-limiting:** once bridged, `detect_structural_holes` no longer finds the pair (it excludes
  connected pairs), so that hole stops re-emitting — the dedup Test 2 wanted, for free.

**Why a dreamstate step, not an nmem-act Action + drive-routing.** The holes already live in the
dreamstate cycle; consolidation belongs in "sleep". Routing graph_hypothesis concerns to a SECOND
actuator would mean splitting michelle's pursuit loop (which actuates ALL drive_intent goals via the
sandbox) — complex, and unnecessary. michelle just flips the flag; no bespoke actuator wiring.
Composes with #4: the world-curiosity a hole seeds still becomes an enriched web goal via the drive
path; bridging runs in parallel and shrinks the *structural* signal volume over time.

## Verification
1. **Unit (nmem-sym):** stub the LLM to affirm a relation → the bridge step calls `upsert_edge` with
   the judged edge_type + a confidence ≤ similarity; LLM declines (`related=false`) → no edge; flag
   off → step is a no-op; malformed/empty LLM reply → skip that hole, no raise.
2. **Live (michelle):** enable; confirm (a) edges appear with `metadata->>'source'='dreamstate:hole_bridge'`,
   (b) `symbol_edges` count rises, (c) previously-recurring `graph_hypothesis` signals for bridged
   pairs stop re-emitting, (d) over time, edge growth lets mechanism/counterfactual hypothesis shapes
   begin to fire (richer curiosity). Guard: K small; eyeball the first bridged edges for sanity (no
   nonsense links) before widening K.

## Open questions for review
- **Q1 — Judge: LLM vs heuristic.** LLM judge (quality, avoids spurious edges; one call/hole) vs a
  cheap heuristic (only bridge ≥0.85 similarity with a generic `related_to` edge, no LLM). *Lean: LLM
  — graph meaning is worth protecting, and we already reuse the backend; heuristic over-links.*
- **Q2 — Home: dreamstate step vs nmem-act Action.** *Lean: dreamstate step (above) — where holes and
  consolidation already live; no pursuit-loop split.*
- **Q3 — Edge provenance:** pass a sentinel `source_ltm_id` vs widen `upsert_edge` with a `source_tier`
  so hole-bridge edges carry an honest non-LTM provenance. *Lean: widen `upsert_edge` (small, and
  correct — the source really isn't an LTM row).*
- **Q4 — Relationship to #4:** bridge AND still let the concern seed an enriched web goal (parallel),
  or treat a bridged hole as fully handled (suppress its web goal)? *Lean: parallel — bridging
  organizes the graph, the web goal learns about the entities; they're complementary, and once the
  hole is bridged it stops re-seeding anyway.*
