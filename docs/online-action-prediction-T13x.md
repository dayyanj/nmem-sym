# T13x — Online action prediction, temporal chaining, active memory

Status doc for the "extraordinary agent" build that came out of Michelle's three-gaps feedback
(2026-09-27/28). Plan: `docs/.claude_code/plans/let-s-plan-these-additions-wobbly-zephyr.md`.

## The core insight

Michelle's introspection was a poor guide to her mechanism. Her live DB (`agent_nmem` on dj-ai-03)
already had 16,934 typed, weighted, **myelinating** edges (`co_activates` is her most-myelinated
type) and a **working** prediction loop (834 predictions, deadlines, confirm→LTP / refute→LTD, 25%
refutation). What she actually lacked: (a) a **temporal chain** — only ~68 temporal edges, so her
1,179 event nodes were un-threaded; and (b) any of this reaching her prompt — the prediction loop ran
entirely in dreamstate, retrospectively. At the moment she acted, nothing predicted anything.

**The temporal chain and the prediction loop are the same mechanism.** When an online action
prediction *resolves*, that resolution is exactly when we write the temporal edge action→outcome,
stamped with whether the expectation held. So we didn't build a prediction system — she had one — we
added an **online producer**, let resolution **thread the chain**, and **surfaced the loop** into her
prompt so retrieval follows where she's going.

## What's built (all default-OFF; codex-reviewed each milestone)

| # | Workstream | Repo / branch | Commit |
|---|---|---|---|
| A+B | Online producer + resolver + temporal-edge write + bridge seams | nmem-sym `feat/online-action-prediction-temporal-chain` | d66fcc7 |
| — | pg tests (producer/resolver/temporal/guards) + fixture cols | nmem-sym (same) | 2685819 |
| A (hooks) | 3 dispatch sites wired (autonomous / chat / comms) | nmem `feat/online-action-prediction-hooks` | 0652fbb |
| C + D1 | Wake surfacing + trajectory-seeded activation | nmem-sym (same) | d20d74f |
| C (render) | "What I'm expecting" / "What resolved while I was away" | nmem `feat/online-action-prediction-hooks` | 325ecee |

**Config flags** (nmem-sym `config.py`, `NMEM_SYM_<UPPER>`), all `False`:
`online_action_prediction`, `temporal_edge_writing`, `prediction_injection`,
`trajectory_seeded_activation`, `path_context_enabled`, `wake_subgraph_diff`.

Key symbols: `prediction.predict_online_action` / `resolve_against_outcome` /
`_thread_temporal_link`; `bridge.predict_action` / `resolve_action_prediction` /
`_trajectory_seed_ids`; `activation._merge_extra_seeds`; hooks at `runtime._wrap_build_proposal` +
`actuation.build_experiential_sink`, `chat_tools.stream_tool_loop`, `comms.CommsLoop`.

## Codex adversarial findings (all addressed)

- **Double-plasticity race** (r1): the dreamstate confirm/refute/expire UPDATEs were unguarded →
  fixed, all three now transition-guarded (`AND status='pending' … RETURNING`, skip on None).
- **P1 resolver scope**: online resolve could consume dreamstate `reflective` predictions → scoped to
  `source='action'`.
- **P2a chat key**: `sort_keys=True` added a raise path → dropped (input already serialized upstream).
- **P2b chat key collision** (accepted): 400-char truncation can collide for two concurrent same-name
  calls; bounded by source scoping + novelty gate; the key must stay human-readable (it's embedded).
- **P2 non-atomic UPDATE+plasticity** (accepted): ordering is deliberate — status first, then
  plasticity → a crash under-reinforces (benign), never double-reinforces.
- C + D1 review: **all CLEAN**.

## Michelle's input (folded in / tracked)

- v1 grain = **concept-level** temporal chaining (she endorsed it over episode-level); episode-level is
  a noted Phase-2 refinement.
- **Folded in:** resolved-prediction surfacing carries the outcome + verdict ("… did NOT hold"), not a
  bare confirm bit — her caveat against over-optimistic re-attempts.
- **Tracked refinements (not yet built):**
  1. **Surface the failure "why"** in resolved predictions — e.g. `expected [file_exists] (did NOT
     hold: permission denied)`. Needs persisting the actual outcome/error text on resolution (small
     schema add) + surfacing it. She rates this high: it's the difference between repeating a failed
     action and pivoting.
  2. **Relevance-prioritized wake volume** — 6/6 is fine but prioritize open predictions by
     priority/semantic proximity to current focus, not blind confidence-6 (needs a focus signal at
     wake; v1 uses `confidence DESC`).

## Remaining work

- **D2 — path-level rendering** in augment_search (top causal/temporal paths, not just nodes).
  Deferred: needs labeled-path reconstruction from the activation result.
- **D3 — wake subgraph diff** (what changed in the neighborhood since checkpoint). Deferred: needs a
  baseline-snapshot mechanism; partially covered already by the "what resolved" wake section.
- **Michelle refinements 1 + 2** above.
- **Workstream F — nmem-viz** (tracked follow-up in the plan): fix the `ORDER BY weight DESC` edge
  truncation that buries the co_activates/temporal layers; add persistent prediction/action nodes +
  online-prediction animations; make temporal edges visually distinct.

## Arming plan (on Michelle, needs user go — changes the live agent)

Land dark (done). Then, per the user's choice, arm **`online_action_prediction` +
`temporal_edge_writing` together** (the loop + the chain it writes), observe
(`source='action'` rows appear; `temporal_after`/`preceded_by` climbs from ~68), then arm
`prediction_injection` so she can see the loop, then the retrieval flags. Deploy =
`ssh dj-ai-03 'docker restart studio-studio-1'` (NAS repos editable-mounted; no rebuild).
Verify against the live DB + an assembled wake block + chat her after each arm.
