# 11 — Procedural / skills (Round 2)

Files: [procedural.py](../../src/nmem_sym/procedural.py), [episodes.py](../../src/nmem_sym/episodes.py),
[capability_canon.py](../../src/nmem_sym/capability_canon.py); bridge `register_skill`/`reinforce_skill`/
`supersede_skill`/`abandon_skill`; host consumers [nmem lessons.py](../../../nmem/src/nmem/agent_core/lessons.py),
[nmem actuation.py](../../../nmem/src/nmem/agent_core/actuation.py), [nmem skills.py](../../../nmem/src/nmem/skills.py).

Defaults: `procedures_enabled=True`, `utility_plasticity_enabled=True`.

## The A2 utility loop IS closed (verified)
outcome → `record_action_outcome(procedure_ids=…)` → `episodes.reward_procedures` (EWMA) →
`find_matching_procedures ORDER BY reward` → surfaced via lessons → acted on. The `::float8` casts
at [procedural.py:753](../../src/nmem_sym/procedural.py#L753) are load-bearing (without them alpha 0.3
truncates to int 0 and the EWMA freezes). Using/failing a procedure genuinely reorders next
retrieval. **But two reinforcement systems coexist and only this one drives ranking** — see U2.

## Findings

### BUG — HIGH — myelination is a one-way ratchet; a skill that goes bad is never demoted
`find_matching_procedures` orders `myelinated DESC, reward DESC, similarity`
([procedural.py:785](../../src/nmem_sym/procedural.py#L785)) — **`myelinated` is the first sort key.**
The failure branch of `reinforce_procedure` ([procedural.py:928-936](../../src/nmem_sym/procedural.py#L928))
raises `ltd_score` and lowers `ltp_score` but **never sets `myelinated = FALSE`** (only the success
branch ever writes the column, → TRUE). So a procedure/skill that was myelinated (8 successes at
`LTP_INCREMENT=0.1` / `MYELINATION_THRESHOLD=0.8`) and then begins consistently failing stays pinned
to the **top of every retrieval forever**, ahead of a non-myelinated procedure with far higher reward
and similarity. Failure cannot dislodge a once-reliable skill. **Fix:** demyelinate when `ltd_score`
crosses a threshold (or when `reward` collapses).

### UNCLOSED LOOP — HIGH — the LTP/LTD reinforcement surface barely reaches retrieval; nmem's `reinforce_skill` failure signal is inert
Retrieval never orders by `ltp_score`/`ltd_score` (the `idx_procedures_ltp` index
[procedural.py:71](../../src/nmem_sym/procedural.py#L71) is unused by any query). LTP changes ranking
*only* if it crosses the myelination threshold; below that, `reinforce_skill(success=True)` changes
nothing retrievable, and `reinforce_skill(success=False)` changes **nothing ever** (LTD unused + no
demyelination, per the HIGH above). So nmem's conscious skill-reinforcement loop
([nmem skills.py:422](../../../nmem/src/nmem/skills.py#L422) → `reinforce_skill`) is almost entirely
**decoupled from what gets retrieved** — only the *separate* A2 `reward` path (different signal,
different caller) actually moves ranking. Two learning systems, one of them wired to nothing.

### UNCLOSED LOOP — HIGH — `procedure_match_rate` is permanently 0.0 (R1 finding confirmed + extended)
`interoception.py:335-337` reads `procedures.match_rate` default 0.0; the only writer
`update_cached_stats` has zero callers (R1 finding #1). **Double-dead here:** even if it were called,
**no code anywhere computes a `match_rate`** — `procedure_stats`
([procedural.py:943](../../src/nmem_sym/procedural.py#L943)) emits only total/by_status/myelinated.
This term feeds the legacy dominance-emotion formula at weight 0.30
([interoception.py:407](../../src/nmem_sym/interoception.py#L407)) as a constant 0.

### BUG — MED — the "edge pattern" abstraction is a fiction (`edge_type_sequence == node_type_sequence`)
`_extract_sequences` iterates `edge_contributions` and `pass`es (edge types never resolved), then
`return node_type_seq, node_type_seq` ([procedural.py:242-282](../../src/nmem_sym/procedural.py#L242)).
So the reinforcement match key `WHERE edge_type_sequence = $1::jsonb`
([procedural.py:581](../../src/nmem_sym/procedural.py#L581)) matches on node-type walks, and the
"Pattern: X → Y (edge/node type sequence)" surfaced to the actuator + fed to the enrichment LLM is
mislabeled node-types. Internally consistent (doesn't strand rows) but the edge-pattern concept is
not real.

### BUG — LOW/MED — the compile-time "confidence" gate is actually path-diversity
`_scan_activation_traces` stores `path_diversity` into `g.confidences`
([procedural.py:217](../../src/nmem_sym/procedural.py#L217)); `_promote_to_procedure` averages it,
compares to `procedure_min_confidence`, and stores/renders it as `avg_confidence`
([procedural.py:573](../../src/nmem_sym/procedural.py#L573)). What enters the procedure pool is
gated by path-diversity, not any measure of correctness — so the pool is only loosely tied to
reasoning success.

### BUG — LOW — reliability can render > 100% ; possible double-count on mirrored skills
`success_count` and `trial_count` are incremented independently on two paths with no `successes ≤
trials` invariant ([procedural.py:594-595,684-685](../../src/nmem_sym/procedural.py#L594)), so
`format_procedure_context` can print "reliability: 5/3". For a `register_skill` row, the A2
`reward_procedures` path and the `reinforce_procedure` path can both increment counts for one action
(host-wiring dependent).

### UNCLOSED LOOP — MED/LOW — off-path retrieval bug + write-only terminal statuses
- With `utility_plasticity_enabled=False`, `find_matching_procedures` orders `myelinated DESC,
  similarity`, `LIMIT`s, *then* filters `sim < threshold` in Python
  ([procedural.py:790-810](../../src/nmem_sym/procedural.py#L790)) — myelinated-but-irrelevant rows
  can fill all slots and get discarded, dropping high-similarity non-myelinated procedures. The A2-on
  branch was fixed for this; the off-branch retains it. (Non-default, so LOW.)
- `superseded`/`retired` statuses are write-only — every consumer filters `status='active'`, and
  `reward_procedures` has `AND status='active'` ([procedural.py:755](../../src/nmem_sym/procedural.py#L755)),
  so a procedure superseded/abandoned mid-pursuit silently drops its outcome. (Note: `abandon_skill`
  writes `"retired"`, not `"abandoned"`.)

## Net learning-closure
An action's *utility outcome* does reorder retrieval (A2 loop — good). But (a) a skill that turns
bad after becoming reliable is **unlearnable** (myelination ratchet), (b) the entire LTP/LTD
reinforcement surface — including nmem's conscious `reinforce_skill` — is **disconnected from
ranking**, and (c) what enters the pool is gated by path-diversity, not correctness.
