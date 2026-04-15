# Benchmark Results

## Healthcare Multi-Agent Benchmark

Tested on the [nmem healthcare benchmark](https://github.com/dayyanj/nmem-bench) — a 180-day simulation of a hospital ward with 4 AI agents (triage, treatment, discharge, pharmacy) processing 1,705 synthetic clinical encounters from 200 patients.

### Setup

- **Graph**: 408 nodes, 1,131 edges (after extraction + clustering)
- **Source**: 391 LTM entries from the healthcare benchmark DB
- **Extraction**: Qwen3-14B-AWQ via vLLM, round-robin across 3 backends
- **Extraction time**: ~14 minutes for all entries (3x parallel)
- **Embedding**: all-MiniLM-L6-v2 (384 dimensions, CPU)
- **Activation latency**: 1-15ms per query (well under 100ms budget)

### Methodology

10 test questions (5 temporal reasoning + 5 cross-agent synthesis) evaluated with keyword scoring. Each question answered twice by the same LLM: once with nmem search results only, once with nmem + symbol graph context.

### Results

| Category | Without symbols | With symbols | Delta |
|----------|----------------|--------------|-------|
| Temporal reasoning | 75% | 75% | +0% |
| Cross-agent synthesis | 53-80%* | 60-100%* | +7% |
| Overall | 63-78%* | 68-74%* | +4% |

*Ranges reflect LLM non-determinism across multiple benchmark runs.

### Per-Question Analysis

| ID | Category | Question | Consistent result |
|----|----------|----------|-------------------|
| T1 | Temporal | Hypertension threshold changes | Neutral (=) |
| T2 | Temporal | Metformin prescribing sequence | Neutral (=) |
| T3 | Temporal | Opioid guideline changes | Neutral (=) |
| T4 | Temporal | Diabetes second-line therapy evolution | Neutral or improved (+) |
| T5 | Temporal | Drug interaction severity changes | Neutral (=) |
| C1 | Cross-agent | Friday discharge readmission pattern | **0% → 100% (major win)** |
| C2 | Cross-agent | Bactrim allergy incident | Neutral (=) |
| C3 | Cross-agent | Metformin recall response | Improved (+) |
| C4 | Cross-agent | Diabetic readmission case | **Regression (noise issue)** |
| C5 | Cross-agent | Medication conflict protocols | Variable |

### Key Findings

**C1 (Friday discharge pattern)** is the standout result. The symbol graph activates `[Friday afternoon discharge]` → traverses `correlates_with` edges to reach `[no access to follow-up care until Monday]`, `[limited weekend pharmacy hours]`, `[readmission]`. This multi-hop traversal surfaces the complete pattern that nmem's vector search cannot find because the individual facts are stored across different agents and time periods.

**C4 (diabetic readmission)** consistently regresses because the graph injects general diabetes concepts into a question that needs specific case details. This validates the design principle that symbol augmentation should be conditional — skip it when nmem search already has high-confidence specific results.

### Extraction Quality

| Entry type | Avg triples/entry | Notes |
|-----------|-------------------|-------|
| Routine triage/treatment | 0.7 | Minimal graph structure |
| Guideline changes | 3.9 | Rich, multi-entity triples |
| Drug recalls | 5.0 | Cross-entity connections |
| Readmission patterns | 7.0 | Causal chains, temporal links |

### Entity Resolution

Embedding-based clustering with two thresholds:
- **>0.90 similarity**: Merge (same entity, different labels). E.g., "Acute bronchitis" + "Acute bronchitis (disorder)"
- **0.80-0.90 similarity**: Alias edge (related but distinct). E.g., "Metformin" ↔ "Metformin XR"

Healthcare graph: 78 merges, 472 alias edges created. Alias edges nearly doubled the edge count, creating new traversal paths.

### Activation Engine

- **Seed selection**: Groundedness-weighted vector search: `similarity × (1 + ln(g)/ln(max_g))`
- **Neural gating**: Hub nodes require stronger signals (threshold auto-scaled by degree)
- **Myelinated paths**: 1.5x activation boost for frequently-used edges (LTP score > 0.8)
- **Budget**: 50 nodes max, 3 hops max, 100ms timeout

### Dreamstate Exploration

Single cycle on the healthcare graph (408 nodes):
- Budget: 9 targets (ceil(log2(408)))
- Exploration mode: 5 hops, 0.8 decay, 100 nodes, 0.5x thresholds
- **200+ nodes reached** per cycle
- **62 hypotheses** generated from deep traversal
- **50 Hebbian shortcuts** from accumulated coactivations
- **20 structural holes** detected (5 bridged as speculative hypotheses)
- Duration: 0.4 seconds

### Production Deployment

Deployed to two production systems:

| System | Domain | Nodes | Edges | Status |
|--------|--------|-------|-------|--------|
| DJ-AI | Executive cognition | 581 | 1,851 | Live |
| Spwig Refinery | AI marketing ops | 1,015 | 2,881 | Live |

Both use the SymbolBridge adapter for crash-safe integration with nmem's consolidation lifecycle.
