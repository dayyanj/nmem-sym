# 29 — nmem core: LTM / search / recall substrate (Round 5)

Files: [tiers/ltm.py](../../../nmem/src/nmem/tiers/ltm.py), [memory.py](../../../nmem/src/nmem/memory.py),
[search.py](../../../nmem/src/nmem/search.py), [importance.py](../../../nmem/src/nmem/importance.py),
[db/models.py](../../../nmem/src/nmem/db/models.py). This is the substrate nmem-sym's hypothesis
grounding + prediction stand on.

## Findings

### BUG — HIGH (code) / MED (impact) — the core `ltm.save()` cannot persist metadata; sym's evidence-write contract is broken at the substrate
Core `LTMTier.save()` ([tiers/ltm.py:51-66](../../../nmem/src/nmem/tiers/ltm.py#L51)) has **no `metadata`
param** and requires positional `agent_id`; `LTMModel` has **no `metadata` column**. But sym's
`observe_hypothesis_evidence` mem-path calls `mem.ltm.save(content=…, key=…, category=…, metadata=metadata)`
([nmem-sym api.py:985](../../src/nmem_sym/api.py#L985)) — **missing the required `agent_id` and passing an
unexpected `metadata` kwarg → `TypeError`.** `observe_outcome` is identically shaped. The
`metadata.hypothesis_id`/`metadata.supports` tags the auto-grounder relies on
([hypothesis.py:1971](../../src/nmem_sym/hypothesis.py#L1971)) are unpersistable through the core save
path — which is why nmem-sym had to bolt on its own `migration 009_nmem_metadata_column` (comment: "nmem
0.7.0 does not ship a metadata column") plus a raw-SQL fallback. **The substrate does not deliver the
metadata-tagging contract sym depends on.** (Impact is MED because the host never calls this API
programmatically — R4 closure — so it fires only via the MCP `memory_hypothesis_evaluate` tool.)

### BUG — HIGH (code) / MED (impact) — the sym fallback insert bypasses the `ltm.saved` event, so evidence rows skip extraction
Because the mem-path is broken, sym's working path is `_ltm_fallback_insert`
([nmem-sym api.py:707-747](../../src/nmem_sym/api.py#L707)) — a direct `INSERT INTO
nmem_long_term_memory` that **bypasses nmem entirely** and emits **no `ltm.saved`** (verified: no emit in
api.py). So sym's own `@memory.on("ltm.saved") → graph.extract` ([bridge.py:6605](../../src/nmem_sym/bridge.py#L6605))
never runs for hypothesis-evidence/outcome rows — triple-extraction on those rows is silently lost.
Grounding survives only because the dreamstate auto-grounder scans the table directly.

### BUG — MED (latent) — embedding dimension hardcoded to 384; non-384 providers warn then fail at write
Every vector column is `VectorColumn(384)` ([db/models.py:147,222,…](../../../nmem/src/nmem/db/models.py#L147)),
tables built via `create_all`. A configured provider with different dims (OpenAI 1536, a 768-dim ST
model — both supported by `_create_embedding_provider`) produces only a **logged warning**
([db/session.py:121-126](../../../nmem/src/nmem/db/session.py#L121)), not a schema change; inserts of
mismatched embeddings then fail. Default sentence-transformers-384 is safe; a provider swap is a
silent-until-write footgun. (Mirrors the sym-side dimension guarding note in R3 doc 20 — but nmem only
*warns*, it doesn't hard-probe.)

### UNCLOSED LOOP — MED — salience decays every cycle but recall ranking ignores it by default
`_update_salience_scores` runs every full consolidation cycle
([consolidation.py:2078](../../../nmem/src/nmem/consolidation.py#L2078)), but the hybrid relevance score
is `vec + fts + recency` only ([search.py:159-167](../../../nmem/src/nmem/search.py#L159)); salience
enters ranking **only** when `salience_rank_weight > 0` (**default 0.0**). Otherwise salience feeds only
recognition *labels* (KNOWN/FAMILIAR/UNCERTAIN), never retrieval *order*. So the decay loop runs every
cycle and changes nothing about what surfaces. (Same disease as skills, doc 28: the reinforcement signal
reaches labels/text, never order.)

### UNCLOSED LOOP — LOW/MED — recall order is static w.r.t. reinforcement; importance never enters the score
`recency_weight` defaults 0.0 ([memory.py:416](../../../nmem/src/nmem/memory.py#L416)), and **importance
never enters the relevance score** — it's used only by the separate `priorities()` path. `access_count`
is bumped on read but only affects recognition labels. So "what surfaces first" does not adapt to
importance/recency/access unless the caller explicitly passes weights.

## Consumers verified (loops that DO close)
- **`memory.surfaced`** has a real subscriber ([recall.py:34](../../../nmem/src/nmem/agent_core/recall.py#L34)),
  emitted by autonomy. Closed. (Though R4 doc 26 noted the recall buffer it feeds is chat-dead.)
- **`ltm.saved` for NORMAL saves** → sym extraction works: the `{id, agent_id, key, version}` payload is
  id-only, and sym re-fetches by id via `graph.extract(entry_ids=[id])` — sufficient. Only the
  fallback-insert path (above) is broken.
- **Auto-importance rescoring** loop closes (gated `auto_importance=True`).

## Learning summary
Recall adapts at the **recognition-label** layer (access + recency + salience → KNOWN/FAMILIAR) but
**not at the ranking layer** (order is pure semantic relevance unless weights are passed). Forgetting
exists as salience decay (floored, never deletes) + `_decay_expired_entries` archival; LTM otherwise
grows unbounded. **The recurring theme holds even at the memory substrate: the adaptation signal is
computed and shown, but retrieval order ignores it.**
