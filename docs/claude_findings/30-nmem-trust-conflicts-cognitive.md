# 30 — nmem core: trust / conflicts / cognitive (belief-integrity) (Round 5)

Files: [trust.py](../../../nmem/src/nmem/trust.py), [conflicts.py](../../../nmem/src/nmem/conflicts.py),
[cognitive.py](../../../nmem/src/nmem/cognitive.py).

Default flags ([config.py](../../../nmem/src/nmem/config.py)): `BeliefRevisionConfig.enabled=True`
(detection + resolution run by default); `agent_trust={}`, `default_trust=0.5`, **`learned_trust=False`**.

## Verdict: conflict detection+resolution runs and does change LTM/shared retrieval; the trust axis and the cognitive deja-vu layer are dead by default.

## Findings

### UNCLOSED LOOP — HIGH (in scope) — the CognitiveEngine deja-vu/delegation layer is dead code
`record_delegation` ([cognitive.py:181](../../../nmem/src/nmem/cognitive.py#L181)),
`find_similar_experience` ([cognitive.py:86](../../../nmem/src/nmem/cognitive.py#L86)),
`complete_delegation`, and `generate_counterfactual` have **zero callers** — grep across nmem + nmem-sym
finds nothing outside `cognitive.py`. `record_delegation` writes `nmem_delegations` and
`find_similar_experience` reads it, but nothing invokes either, so the "learn from a similar past
delegation" loop never runs. (`agent_core/delegation.py` is a *separate* durable task-inbox that also
touches a `nmem_delegations` lifecycle but never uses `CognitiveEngine` — confirming the prior note that
this deja-vu is unrelated to sym's relational delegation, and additionally unconsumed.)

### BUG — MED — entity-tier conflict resolution writes a `superseded` status that entity search never reads
`resolve_conflict` marks the loser `status="superseded"` for any table
([conflicts.py:601](../../../nmem/src/nmem/conflicts.py#L601)). LTM/shared search drop non-`validated`
rows — but `EntityMemory.search` builds `where_parts=["1=1"]` with **no status filter**
([tiers/entity.py:311-359](../../../nmem/src/nmem/tiers/entity.py#L311)), and `hybrid_memory_search` adds
none. Entity is a scanned conflict table, so a **superseded entity belief keeps surfacing in recall** —
the resolution is a no-op for entity retrieval.

### UNCLOSED LOOP — MED — the agent-trust tiebreaker can never fire under default config
`resolve_conflict` step 2 requires `abs(trust_a - trust_b) >= 0.1`
([conflicts.py:553](../../../nmem/src/nmem/conflicts.py#L553)). With `agent_trust={}` +
`default_trust=0.5`, every agent resolves to exactly 0.5, so the gap is always 0 and resolution always
falls through to recency. Out of the box, "agent trust" is a **dead tier** in the priority chain.

### LEARNING — MED — earned trust is fully wired but inert by default
The write (`_record_trust_outcome`, correctly grounding-gated, [conflicts.py:620](../../../nmem/src/nmem/conflicts.py#L620))
and read (`_load_learned_trust` → `effective_trust`) paths are present and coherent, but both are guarded
by `learned_trust` (**default False**). When off, `AgentTrustModel` is never written or consulted → trust
dead-ends. `AgentTrustModel` is read/written **only** in `conflicts.py`. (This is the "trust ledger
landed" from prior memory — it landed but is off, and its only consumer is the tiebreaker that itself
can't fire, #above.)

### UNCLOSED LOOP — LOW/MED — `conflict.detected` event has no subscriber
`emit_conflict_events` fires from all three tier saves and is advertised as a public event
([memory.py:1183](../../../nmem/src/nmem/memory.py#L1183)), but **no handler registers** — nmem has none,
and sym subscribes only `ltm.saved`. Conflicts are still *pull*-surfaced via `list_conflicts` → the
`memory_check_conflicts` MCP tool + CLI (a human can see them), but the push path dead-ends.

### OBSERVATION — nmem belief revision and sym's coherence/reconcile drive are DISJOINT
Sym's coherence drive operates only on sym's **own** hypothesis ledger (`supersede_competitors`,
`status='superseded'`) fed by `hypothesis.disputed`/`extraction.contradiction`; it never reads nmem's
`MemoryConflictModel`/`conflict.detected` (grep of sym = nothing). nmem's conflicts are resolved solely
by nmem consolidation (`_resolve_conflicts`, default-on). **No double-write race — but no cross-checking
either:** the same belief stored in LTM (arbitrated by nmem) and reasoned over as a hypothesis
(arbitrated by sym) is settled by two independent mechanisms that never consult each other. A belief
nmem marks `superseded` can still be a `grounded` sym hypothesis, and vice versa.

## Net
Conflict detection+resolution is the one belief-integrity loop that runs and bites (LTM/shared: loser →
superseded → filtered). Dead by default: entity-tier resolution (silently ignored by entity search),
the entire trust axis (tiebreaker can't fire + learned-trust off), and the cognitive deja-vu delegation
layer (unreferenced). Trust is "landed but never spent."
