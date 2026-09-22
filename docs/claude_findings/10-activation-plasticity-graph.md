# 10 — Activation / plasticity / graph substrate (Round 2)

Files: [activation.py](../../src/nmem_sym/activation.py), [plasticity.py](../../src/nmem_sym/plasticity.py),
[graph.py](../../src/nmem_sym/graph.py). This is the substrate every recall / hypothesis / prediction
path stands on. **I read this one myself.**

## Verdict: the strongest, most fully-closed part of the system after the drive loop.

Spreading activation ([activation.py:205](../../src/nmem_sym/activation.py#L205)) is correct: ANN
prefilter → groundedness-weighted re-rank → threshold-gated hop expansion with timeout/budget guards,
myelination boost, and somatic-marker modulation. Firing thresholds scale with node degree
(`0.3 + degree/50`, capped 0.9, [graph.py:176](../../src/nmem_sym/graph.py#L176)) — a genuine
homeostatic brake so hubs don't runaway-fire. **All the learning loops close:**

| Loop | Producer | Consumer | Closed? |
|------|----------|----------|---------|
| Traversal counts | `record_traversal` (every activation) | dreamstate exploration score `groundedness/(1+activation_count)` ([dreamstate.py:114](../../src/nmem_sym/dreamstate.py#L114)); novelty detection ([relational_eval.py:169](../../src/nmem_sym/relational_eval.py#L169), [bridge.py:7550](../../src/nmem_sym/bridge.py#L7550)); prediction "imagine" ([prediction.py:1334](../../src/nmem_sym/prediction.py#L1334)); hypothesis novelty ([hypothesis.py:668](../../src/nmem_sym/hypothesis.py#L668)) | ✅ |
| Co-activation → Hebbian shortcuts | `record_coactivations` | `run_hebbian_pass` ([dreamstate.py:1028](../../src/nmem_sym/dreamstate.py#L1028)) creates `co_activates` edges | ✅ |
| Outcome → LTP/LTD → weight | hypothesis grounding, prediction grounding, `credit_surfacing` ([dreamstate.py:1062](../../src/nmem_sym/dreamstate.py#L1062)) | `spread_activation` reads `weight`/`myelinated`/`somatic_marker` | ✅ |
| Surfacing credit | `credit_surfacing` (has an anti-collapse **diversity guard**, [plasticity.py:259](../../src/nmem_sym/plasticity.py#L259)) | edge weights + somatic markers | ✅ |

## Findings (all LOW / observational — no cognition-breaking defect found)

### OBSERVATION — LOW — `min_seed_similarity` is gated against the groundedness-boosted score, not raw cosine
`find_seed_nodes` returns rows with `similarity` **overwritten** by `weighted_score`
(`= (1-cos_dist) * (1 + ln(groundedness)/ln(max_g))`, up to ~2×) at
[activation.py:133-135](../../src/nmem_sym/activation.py#L133). `spread_activation` then applies the
seed cutoff `if s["similarity"] < p.min_seed_similarity` ([activation.py:239](../../src/nmem_sym/activation.py#L239))
to that boosted value, and seeds initial `activation = weighted_score * salience`
([activation.py:243](../../src/nmem_sym/activation.py#L243)). Consequence: a highly-grounded but
semantically weak node can pass the seed gate and seed with activation > 1.0. Intended (groundedness
is meant to matter), but the `min_seed_similarity` knob does **not** mean "minimum cosine similarity"
as its name implies — worth a comment so nobody tunes it expecting raw cosine.

### OBSERVATION — LOW — the plasticity docstring promises passive "use-it-or-lose-it" LTD that the code does not do
[plasticity.py:1-8](../../src/nmem_sym/plasticity.py#L1) says edges "weaken when traversed but unused
(LTD)." In the activation path, traversal only bumps `traversal_count`
([plasticity.py:24](../../src/nmem_sym/plasticity.py#L24)) — **no LTD is applied for mere non-use.**
LTD fires *only* on explicit negative outcomes (hypothesis dispute, prediction refute, negative
`credit_surfacing`). Combined with the asymmetric weight updates (LTP `+incr*0.5` vs LTD `-incr*0.3`)
and no time-based weight decay for symbolic edges (only relational edges decay,
`decay_relational_edges`), the symbolic graph's edge weights are **monotonic-upward-biased**: they
rarely fall unless something explicitly disputes them. Not a bug, but over a long deployment the
graph tends toward saturation (many high-weight edges), which erodes activation selectivity. If
recall relevance degrades over months, this asymmetry is the first place to look. Consider a slow
symbolic-edge weight decay to complement the outcome-driven LTD.

### OBSERVATION — informational — activation values are unbounded above 1.0
Seed activation (`weighted_score * salience`) and accumulated `total_activation` are not normalized
to [0,1]. Downstream gates are absolute thresholds so this is self-consistent, but any future code
that assumes activation ∈ [0,1] (e.g. treating it as a probability) would be wrong.

## What I verified
- `run_hebbian_pass` / `credit_surfacing` both driven from dreamstate (which runs nightly +
  growth-triggered — established R1); `traversal_count`/`activation_count` have many live readers
  (table above, grep-confirmed).
- LTP/LTD SQL correct (LEAST/GREATEST clamps; myelination on `ltp_score >= MYELINATION_THRESHOLD`).
- No LLM/embedding call inside the hop loop (activation is pure-SQL, cheap); timeout + node budget
  both enforced.
