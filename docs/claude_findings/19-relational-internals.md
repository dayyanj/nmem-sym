# 19 — Relational internals: consolidator / surface / attunement / budget (Round 3)

Files: [relational_consolidator.py](../../src/nmem_sym/relational_consolidator.py),
[relational_surface.py](../../src/nmem_sym/relational_surface.py), [attunement.py](../../src/nmem_sym/attunement.py),
[relational_budget.py](../../src/nmem_sym/relational_budget.py).

> R1 doc 08 covered the lane at the producer/consumer wiring level. This is the line-by-line maths.
> **Good news: the maths is largely correct** (long non-findings list below). Two new issues.

## Findings

### BUG — MED — the active relational actuator truncates enrichment to `attend_k` even with ZERO relational signal
In `active` mode (default, `config.py:656`), when `len(activated_nodes) > attend_k` (default 16),
`_apply_relational_attention` always calls `select_attended(cands, directive.attention_boost or {}, …)`
and then drops the non-attended nodes ([bridge.py:7530-7565](../../src/nmem_sym/bridge.py#L7530)). When
`attention_boost = {}` (a new agent, or a turn whose activation contains no relationship counterpart),
`select_attended` still returns a salience-top-k set, so enrichment is narrowed to 16 nodes **re-ranked
by base salience rather than activation** — on ordinary turns where the relational self contributes
nothing. This contradicts the config's own justification for default-active ("a new agent with no
grounded beliefs is inert until beliefs form"). Fires routinely for a saturated-activation agent like
michelle. Fix: no-op the truncation when the boost/stance is empty.

### BUG — LOW — novelty "bottom quartile" is actually a ">= 25th-percentile band"
[bridge.py:7561-7562](../../src/nmem_sym/bridge.py#L7561):
`cut = counts[int(len(counts)*0.25)]; novel = activation_count <= cut` includes the whole tie-band at
the 25th-percentile index, so it marks **more** than the bottom quartile as "novel" (comment says
"bottom-quartile"). Widens novelty protection slightly; imprecise vs its stated contract, not harmful.

### UNCLOSED LOOP — MED — `sweep_non_ecological_edges` (attribution repair) is built + tested but never scheduled
(Re-confirmed from R1 doc 08 U1, now with the internal detail.) `decay_relational_edges` and
`consolidate` are wired into dreamstate ([dreamstate.py:794](../../src/nmem_sym/dreamstate.py#L794)),
but the one-time repair sweep ([relational_consolidator.py:526](../../src/nmem_sym/relational_consolidator.py#L526))
is called nowhere. So the write-time filter `is_ecological_counterpart` blocks *new* pollution, but any
historically-accreted non-ecological edge (the agent's own goal/task/self nodes that gathered
engagement mass — the documented michelle "half the top relationships were her own task descriptions"
case) stays `valid_until IS NULL` and leaks into every stance/deference/narrative read. The repair loop
is dead.

### UNCLOSED LOOP — LOW — `relational_edges_for_owner` has no consumer
[relational_consolidator.py:492](../../src/nmem_sym/relational_consolidator.py#L492) — docstring
self-admits "For future consumers." Dead read helper; live reads go through `relational_surface`.

## Checked clean (verified correct — recorded so the maths isn't re-audited)
- **Decay** (`decay_relational_edges`): `mass*=factor`, `swv*=factor` cools strength while preserving
  the valence mean; `last_decayed=NOW()` reset on both reinforcement and decay so fresh mass isn't
  retro-aged; `factor<0.9999` skip and `GREATEST(0,…)` sound; TIMESTAMPTZ throughout.
- **All divisions guarded** (`strength_of` k≤0, `valence_of` mass≤0, `_norm` hi≤lo, `backoff_multiplier`
  base≤0, `decay_cost`). `reduce_affect` valence sign correct.
- **Attunement**: `whether_now` is suppress-only with correct baseline-deviation wiring;
  `update_brake_efficacy` direction correct (warm→down/damped, cold→up/full) and matches the bridge
  delta ([bridge.py:1153-1157](../../src/nmem_sym/bridge.py#L1153)); `deference_for` IS awaited
  ([obligation_extraction.py:210](../../../nmem/src/nmem/agent_core/obligation_extraction.py#L210)).
- **Budget** (`effective_interval`/`backoff_multiplier`/`effective_cost`/`step_reciprocation`/
  `deepen`/`cool_intimacy`/`may_initiate`) all clamped and correctly wired.

## Learning-closure (when the lane is enabled — default-on internals)
Live and behavior-changing: attunement brake scales outreach worth; brake-efficacy learning updates
per-person state; reciprocity/intimacy/backoff feed `may_initiate`; decay/consolidate run each cycle;
`situated_directive_for`→`select_attended` reorders retrieval in active mode;
`relational_self_prose`/`_role` reach nmem continuity; `deference_for` feeds the obligation gate. The
only inert internals are the two unclosed loops above.
