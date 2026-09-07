# Edge-type auto-promotion (BL-1 / sweep C.a) — design

**Status:** design (build gated on founder review). **Written:** 2026-09-07.
**Blast radius:** `nmem-sym` extraction — additive + **default-off** (new flag; new tiny table; no
change to `DEFAULT_EDGE_TYPES`), so DJ-AI (frozen) stays byte-identical until it opts in.

## Problem (BL-1, quantified on michelle)
The extractor accepts only edge types in the static `DEFAULT_EDGE_TYPES` (causal/mechanism/structural/
temporal/associative[just `related_to`]/self-model/procedural). Real WORLD relations michelle keeps
extracting are rejected to `symbol_edge_type_proposals` with nothing to promote them: `contains`(3),
`offers`(3), `uses`(2), `sells`, `has_price`, `is_licensed_under`, `hosts`, … So her graph stays
associative/structural and misses world structure — starving world-model (A-i.3), abductive/analogical
hypotheses (C), #4 concerns, #5 holes. (Her graph: 1679 edges, ~1.3% causal; world relations queued.)

## Design — data-driven promotion (no vocab guessing; general for any agent)
Admit a rejected relation once it has RECURRED across enough distinct sources — the system learns its
own domain vocabulary. Two mechanisms already exist and we compose them:
- the reject path **stores the whole `triple_data`** "so promotion can replay it later without re-running
  the LLM" (extract.py:689) — one row per `(domain, label, source_ltm_id)`, so `count(distinct
  source_ltm_id)` per label = recurrence-across-sources; and
- the extraction caller **already unions a passed-in `edge_types` with `DEFAULT`** (extract.py:908) — so
  the accepted vocab is injectable.

New pieces:
- **Config:** `extract_autopromote_edge_types_enabled: bool = False`, `extract_autopromote_min_sources:
  int = 3`.
- **`symbol_promoted_edge_types(label PK, promoted_at, source_count)`** — tiny, lazily-created ledger of
  admitted relations (default-off → never created).
- **`promote_edge_types(pool, embedder, *, min_sources)`** (new, extract.py): for each proposed label
  with `count(distinct source_ltm_id) ≥ min_sources` not yet promoted → (1) insert into
  `symbol_promoted_edge_types`; (2) **replay its held `triple_data`** into real edges via `upsert_node`/
  `upsert_edge` (retroactively rescues michelle's queued relations); (3) delete those now-promoted
  proposal rows. Best-effort, returns #promoted. Runs in the extraction full-cycle (has pool+embedder),
  gated on the flag.
- **Forward-accept:** the extraction caller sets `edge_types = <promoted labels from the ledger>` so
  future extractions of a promoted relation are accepted (not re-proposed). One cheap `SELECT label`
  per cycle.

Net: a novel relation is rejected+recorded the first `min_sources-1` times (unproven noise never
promotes), then — once genuinely recurring — promoted: its backlog replays into edges AND it's accepted
going forward. Off by default; DJ-AI unaffected.

## michelle rollout
Enable the flag. On the next extraction cycle, `contains`/`offers`/`uses` (already ≥3/≥2 sources)
promote: their held triples replay into edges, and they're accepted henceforth. Lower `min_sources` to
2 for michelle if we want `uses`/`property` in immediately.

## Verification
1. **Unit (nmem-sym):** seed N proposals for a label across N distinct source_ltm_ids + valid
   triple_data; `promote_edge_types(min_sources=N)` → label in `symbol_promoted_edge_types`, edges
   created from the replayed triples, proposal rows gone; a label below threshold → untouched; flag off
   → no-op.
2. **Live (michelle):** enable + trigger an extraction/consolidation cycle → confirm `contains`/`offers`
   edges appear (`metadata`/edge_type), `symbol_edge_type_proposals` shrinks, `symbol_promoted_edge_types`
   lists them; graph gains world structure (edge-type variety up). Then the default-on abductive/
   analogical shapes have more to work on (observe over following cycles).

## Open questions
- **Q1 — `min_sources` default:** 3 (conservative) vs 2 (michelle's `uses`/`property` get in now).
  *Lean: default 3 in the lib; michelle sets 2 to clear her existing backlog, then raise.*
- **Q2 — promoted store:** dedicated `symbol_promoted_edge_types` table *(lean — clean accepted-vocab
  query, keeps proposals as pure queue)* vs a `promoted_at` column on the proposals table.
- **Q3 — hypothesis path weight for promoted types:** they won't be in `HYPOTHESIS_EDGE_TYPE_WEIGHTS`
  (default weight). Fine for world/structural edges; note it. *Lean: treat promoted as associative
  weight (0.2) unless a curated causal.*
- **Q4 — where promotion runs:** extraction full-cycle *(lean — where proposals are born)* vs a
  dreamstate step. Either is flag-gated + best-effort.
