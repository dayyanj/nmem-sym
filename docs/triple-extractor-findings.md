# Triple extractor — findings from a physics-corpus run

Notes from operating `SymbolGraph.extract()` against ~40 arxiv physics papers
in the `physics-advisor` project (commit history in
`/mnt/nas_projects/apps/physics-advisor/`). The bridge ran in-process with
`extract_on_ltm_saved=True` and drives enabled; every `mem.ltm.save()` of a
paper summary triggered an immediate triple extraction.

The triple extractor *works*. The points below are about where it leaks signal
and what could be tightened.

## Setup, briefly

- Model: `Qwen/Qwen3-14B-AWQ` on two vLLM endpoints (round-robin).
- Domain: `physics-advisor`. Extension edge types: 32 physics-flavoured on
  top of `DEFAULT_EDGE_TYPES` (36). Total: 68 canonical edge types presented
  to the LLM via `"Use ONLY these edge types: {edge_types}"`.
- Inputs: paper title + 1-2 sentence summary per LTM entry (the dense bit
  the extractor sees).
- Runs: one fresh pass on 41 papers (~120 triples / 177 nodes / 123 edges),
  then a re-extract pass after broadening the edge set
  (~159 triples / 286 nodes / 245 edges).

## Findings

### 1. Hard-coded vocabulary loses real triples silently

Across the two runs the LLM proposed ~75 distinct edge labels we hadn't
declared, each one triggering an `Invalid edge_type 'X' — skipping` warning
and dropping the triple on the floor. The proposals were rarely garbage —
most were semantically reasonable physics or scholarly relations. Highest-
frequency drops from the first 41-paper run:

| proposed | drops | nature |
|---|---:|---|
| affects | 6 | general causal |
| modifies | 3 | general causal |
| depends_on | 3 | dependency |
| reduces, obeyed_by, has_property, enhances, enables, derives, combines, capable_of | 2 each | mostly physics-meaningful |
| coupled_to | 2 | **synonym of our existing `couples_to`** |
| proposes, demonstrates, contrasts_with, used_for, serves_as, detects | 1 each | scholarly |

After we extended the canonical set to absorb the high-frequency drops and
re-ran, the LLM produced ~30 new variants we still hadn't anticipated
(`imposes`, `shows`, `discusses`, `regularizes`, `discovers`, ...). The
ceiling on what a curated set can capture is bounded by the maintainer's
ability to predict LLM phrasing — which scales poorly.

### 2. Morphology fragmentation: same relation, different surface form

`couples_to` and `coupled_to` are the same relation. The LLM reaches for
both. With only the active form declared, the past-participle gets dropped.
Same story with `described_by` vs `describes` (direction reversed, also
treated as different). The current taxonomy treats these as orthogonal.

This is partly fixable by listing both forms — but it's a workaround.
Underlying it: edge labels are string-identity primitives. There's no
notion of "these two labels mean the same thing."

### 3. The proposals are observable but unrecorded

`extract_triples_llm` (or wherever the validation happens — the warning
comes from extract.py) sees the rejected proposals at call time. They're
logged to stderr and then gone. There's no way to ask "show me what edge
types my corpus has wanted but hasn't been allowed to use" without
grepping logs. So the data we'd need to evolve the taxonomy is being
discarded.

### 4. Domain-blind defaults vs domain-specific seeds

`DEFAULT_EDGE_TYPES` is a healthcare-and-bug-tracking-flavoured set
(`triggers`, `resolves`, `increases_risk`, `observed_by`, etc.). It works
because nmem-sym was built for those use cases. For a physics corpus, the
defaults are a sparse cover at best — most physics relationships have to
be added by the caller. That's fine in principle (the API supports it),
but the *cost* of getting the caller-supplied set wrong is silent triple
loss, which doesn't surface until you query and find concept clusters
that should be connected and aren't.

## Proposed enhancements

Ranked rough impact / effort. The first one is the load-bearing change;
the rest get easier once it's in place.

### A. Persist rejected proposals (load-bearing)

New table `symbol_edge_type_proposals`:

```sql
CREATE TABLE symbol_edge_type_proposals (
  id              BIGSERIAL PRIMARY KEY,
  proposed_label  TEXT NOT NULL,
  domain          TEXT,
  source_entry_id BIGINT,                   -- LTM entry that produced it
  subject_label   TEXT,                     -- diagnostic context
  object_label    TEXT,
  confidence      REAL,
  reason          TEXT,                     -- e.g. 'not_in_canonical_set'
  promoted_to     TEXT,                     -- nullable; canonical label it ended up as
  created_at      TIMESTAMP DEFAULT now()
);

CREATE INDEX ON symbol_edge_type_proposals (proposed_label, domain);
CREATE INDEX ON symbol_edge_type_proposals (created_at);
```

Change the "skip" branch of `extract.py` to **insert into this table and
then skip** rather than just log. ~20-line patch.

This unlocks every downstream improvement: you can now answer "what's the
distribution of rejected proposals," "what's been proposed but never
promoted," "what's recurrence by domain."

### B. Promotion: manual via CLI, then automatic via threshold

After (A), promotion becomes a query:

```bash
nmem-sym proposals --domain physics-advisor --min-count 3 --min-papers 2
# → shows candidates the corpus has proposed ≥3 times across ≥2 papers
nmem-sym proposals promote affects modifies depends_on
# → adds them to a persistent canonical_edge_types table keyed by domain
```

Existing `DEFAULT_EDGE_TYPES` can stay as the bootstrap set; the
domain-specific extensions become DB rows that survive process restarts.
Manual promotion first, automatic threshold-based promotion later if it
proves stable.

### C. Synonym handling — embedding-based, deferred

For the `couples_to` / `coupled_to` problem: when a new proposal comes in,
embed its label and compare against existing canonical labels. Above some
cosine threshold, route the triple to the existing canonical label
(record the alias). Below, treat as new.

This is the right structural fix but it's also the one that needs careful
tuning. Defer until after (A) and (B) have produced enough data to
benchmark threshold choices against.

### D. Re-extract-on-promotion

When a label is promoted from `proposed` to canonical, the triples that
were originally dropped are now valid. A re-extract job that targets
LTM entries which produced the now-promoted label would recover that
signal without re-processing the entire corpus. The proposals table
already has `source_entry_id`, so the job is just `SELECT DISTINCT
source_entry_id FROM symbol_edge_type_proposals WHERE proposed_label IN
(...)` → `SymbolGraph.extract(entry_ids=[...])`.

### E. Observability: per-domain proposal stats

A small CLI or stats endpoint to surface "what's being proposed but
rejected, by domain, by recency." Trivial after (A). High-value because
it makes the open-vocabulary tension visible without anyone having to
grep logs.

### F. Confidence-aware drops

The LLM emits a per-triple confidence already. Currently a low-confidence
triple with a valid edge type lands, and a high-confidence triple with
an unknown edge type doesn't. Inverting that — at least logging the
confidence with the proposal — would let promotion decisions weigh
"this label was always proposed at 0.9" higher than "this label appeared
once at 0.5."

## What physics-advisor did as a stopgap

Two iterations on the canonical set (commits `5ea46d7` and `c7d1e92` in
the physics-advisor repo). After the second pass the taxonomy is 32
physics-flavoured + 36 nmem-sym defaults = 68 total. Re-extracting 41
papers with the broader set added 122 edges (123 → 245) and 109 nodes
(177 → 286). Still leaving ~43 proposals on the floor in the second run.

This is the "guess and check" loop the proposals above are designed to
end.

## tl;dr

The hardest change is (A) — one new table, one branch flipped in
extract.py. Everything else stacks on it. Without (A), every domain
using `SymbolGraph` is silently losing triples it can't see and can't
recover.
