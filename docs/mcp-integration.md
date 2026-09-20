# MCP Integration

nmem-sym extends nmem's MCP server with seven symbolic-cognition tools so Claude Code, Cursor, and other AI tools can reason over a typed knowledge graph — not just recall memory.

If you already use nmem's MCP, adding nmem-sym is one env var. The seven `memory_*` tools appear alongside nmem's existing tools; the LLM sees them as one memory-and-reasoning surface.

## Setup

### 1. Install nmem-sym

```bash
pip install -e /path/to/nmem-sym
```

nmem-sym is BSL 1.1 licensed and not on PyPI — install from source.

### 2. Enable in your MCP config

Edit your `.claude.json` (or the equivalent for your AI tool) and add `NMEM_SYMBOLIC_ENABLED` to the nmem env block:

```json
{
  "mcpServers": {
    "nmem": {
      "command": "nmem-mcp",
      "env": {
        "NMEM_DATABASE_URL": "postgresql+asyncpg://nmem:nmem@localhost:5433/nmem",
        "NMEM_EMBEDDING__PROVIDER": "sentence-transformers",
        "NMEM_SYMBOLIC_ENABLED": "1",
        "NMEM_SYM_VLLM_BACKEND": "http://localhost:8000/v1",
        "NMEM_SYM_VLLM_MODEL": "Qwen/Qwen3-14B-AWQ"
      }
    }
  }
}
```

The `NMEM_SYM_VLLM_*` vars point at any OpenAI-compatible endpoint. Without them the storage-only tools (`memory_hypothesis_stats`, `memory_hypothesis_list`, etc.) still work, but generative tools that need to score paths (`memory_hypothesize` non-dry-run) return empty results.

### 3. Restart your AI tool

The nmem MCP server picks up the new tools on next start. When you check available tools, you should see the seven `memory_*` tools listed below alongside nmem's original memory tools.

## Verify wiring

Call this from your AI tool:

```
memory_hypothesis_stats()
```

Success (empty graph is fine — the shape is what matters):

```json
{
  "total": 0,
  "by_type": {},
  "hit_rate_v06": null,
  "hit_rate_v06_reason": "insufficient_sample",
  "refutation_rate": null,
  "competition_count": 0
}
```

Failure returns `{"reason": "nmem-sym not wired"}`. See [Troubleshooting](#troubleshooting).

## Available tools

The seven tools all follow nmem's convention — JSON strings, `memory_*` prefix.

### `memory_augment`

Activate the symbol graph on a query and get typed connections back. Use to enrich prompts with graph structure the raw memory search wouldn't surface.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `query` | string | required | Concept, question, or observation to activate from |

Returns activated subgraph context (multi-line string) plus a list of relevant grounded hypotheses.

### `memory_hypothesize`

Generate hypotheses that would answer a specific question. Runs the closed-loop cascade (path_bridge + abductive by default) seeded on the question.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `question` | string | required | Natural-language question to hypothesise about |
| `shapes` | list[str] | `null` | Restrict to specific shapes. Default `["path_bridge","abductive"]`. Others: `mechanistic`, `counterfactual`, `exception`, `analogical_completion` |
| `max_per_shape` | int | `3` | Cap candidates per shape |
| `store` | bool | `true` | If `false`, dry-run — no rows persisted, no journal or curiosity side effects |

Returns a list of candidates with `hypothesis_type`, `description`, `mechanism`, `test`, `plausibility`, `confidence`, `surprise_level`.

### `memory_hypothesis_stats`

Belief health snapshot — how well the system's speculations hold up over time.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| _(none)_ | | | |

Returns `total`, `by_status`, `by_type`, `hit_rate`, `hit_rate_v06` (nullable — see below), `average_evidence_score` (belief strength of speculative hypotheses), `competition_count` (speculative hypotheses with rivals), plus belief-revision health: `refutation_rate`, `self_confirmed_rate`, `unfalsifiable_rate`, `self_model_endpoint_rate` and the retention-neutral `ledger_*` family.

**`hit_rate_v06` is nullable.** It is `null` until the loop has produced at least `hypothesis_min_resolved_sample` terminal verdicts *and* at least one refutation; `hit_rate_v06_reason` reports which guard fired. A revision rate containing no revisions cannot distinguish "always right" from "cannot detect wrong" — it read a flawless `1.000` on precisely that basis before this guard existed. Prefer `refutation_rate` (never suppressed) and the `ledger_*` fields, which are computed over an append-only verdict ledger and so are not skewed by the status-asymmetric retention TTLs.

### `memory_hypothesis_list`

Retrieve hypotheses ordered by created_at DESC.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `status` | string | `null` | Filter: `speculative` \| `grounded` \| `disputed` \| `superseded` \| `archived` |
| `hypothesis_type` | string | `null` | Filter by shape |
| `limit` | int | `10` | Max rows (capped at 100) |

Returns rows with id, type, description, status, scores, evidence counts, seed_query, timestamps.

### `memory_hypothesis_explain`

Full lineage for a single hypothesis. Use this to understand why the system believes (or disputes) something.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hypothesis_id` | int | required | The hypothesis id from `memory_hypothesis_list` |

Returns path_nodes, path_edges, test_predicate, evidence_ids, evidence counts, competes_with, superseded_by, surprise_source, seed_query, journal tier, timestamps.

### `memory_hypothesis_evaluate`

Explicit agent verdict on a hypothesis. Four semantics — pick based on your confidence.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hypothesis_id` | int | required | The hypothesis to evaluate |
| `verdict` | string | required | See table below |
| `notes` | string | `""` | Optional notes captured in the audit trail |

| Verdict | What happens |
|---|---|
| `confirms` | One supporting observation toward the N=3 evidence threshold. Closed-loop watcher decides when to transition. |
| `refutes` | One refuting observation toward the N=3 refutation threshold. |
| `decisive_confirm` | Direct transition to `grounded` — skips accumulator. Use only for high-confidence verdicts. |
| `decisive_refute` | Direct transition to `disputed` — skips accumulator. |

Returns `{outcome, verdict, ltm_id | new_status}`.

### `memory_symbol_stats`

Graph shape snapshot — useful for spotting degeneracies like a hub node accumulating too many edges.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| _(none)_ | | | |

Returns `nodes`, `nodes_archived`, `edges`, `edge_types` (map of type → count, top 50), `proposals`.

## What changes about existing tools

Enabling `NMEM_SYMBOLIC_ENABLED=1` also changes one existing nmem tool:

**`memory_briefing`** auto-appends a `### Relevant grounded hypotheses` section when a query is provided. This is the "the LLM benefits without needing to know" pattern — briefings you're already using become symbolically enriched.

Opt out with `NMEM_BRIEFING_INCLUDE_SYMBOLS=0` if you need strict backwards-compat briefing shape.

## CLAUDE.md snippet

Teach Claude when to reach for the symbolic tools. Paste into your project's CLAUDE.md alongside the nmem section:

```markdown
## Symbolic reasoning (nmem-sym)

This project also has a typed knowledge graph on top of nmem's memory.
Use these tools when reasoning needs *typed connections*, not just recall.

### When to use symbolic tools

**Before proposing a change with unclear downstream effects:**
- `memory_hypothesize("what does changing X affect?")` → get candidate causes
  and effects the graph has learned

**When you want to know why the system believes something:**
- `memory_hypothesis_explain(id)` → full lineage: path, evidence trail,
  what it competes with

**When you want to check the system's belief health:**
- `memory_hypothesis_stats()` → belief-revision health (refutation/self-confirmation/unfalsifiable rates), evidence strength

**When you have a verdict on a claim:**
- `memory_hypothesis_evaluate(id, "confirms")` → one vote toward N=3
- `memory_hypothesis_evaluate(id, "decisive_confirm")` → immediate transition
  (use only when highly confident)

**When enriching a prompt beyond raw memory:**
- `memory_augment(query)` → activated subgraph + relevant hypotheses
- (or just call `memory_briefing` — it auto-includes hypotheses now)

### Verdict guide (memory_hypothesis_evaluate)

- `confirms` / `refutes` — one supporting/refuting observation, closed loop
  decides when to transition (default N=3)
- `decisive_confirm` / `decisive_refute` — direct transition, skips accumulator
```

## How it works in practice

1. **Claude asks a question**: calls `memory_hypothesize` or `memory_augment`
2. **The graph generates candidates**: LLM-scored path_bridge + abductive shapes
3. **Every night**: the dreamstate cycle checks pending hypotheses against LTM evidence, transitions them to `grounded` or `disputed` as evidence accumulates
4. **Surprise events fire abductive**: when a prediction fails or a hypothesis is refuted, the abductive generator proposes candidate causes automatically — no LLM prompting required
5. **Next conversation**: Claude searches memory, gets a briefing that includes grounded hypotheses relevant to the query, and picks up context the system reasoned about while it wasn't watching

The net effect over time: the system doesn't just remember — it forms testable beliefs, checks them against reality, and revises them.

## Autonomy: what runs without you prompting anything

Once wired via MCP, these run in the background:

- **Nightly dreamstate**: hypothesis generation + auto-grounding + Hebbian shortcuts + salience decay
- **Full-cycle clustering**: hourly entity resolution across recent concepts
- **Extract-on-LTM-save**: every `memory_store` fires triple extraction
- **Drive tick loop**: 1s cadence, drives fire intents when pressure builds
- **Surprise triggers**: `prediction.failed`, `hypothesis.disputed`, `extraction.contradiction` route into abductive generation
- **Journal tier refresh**: orphaned hypotheses archived early; important ones get extended TTL

You don't call anything for these — they happen because the MCP server is running.

## Configuration reference

All env vars go in the same env block as `NMEM_SYMBOLIC_ENABLED`. Defaults preserve existing behaviour; set only what you want to change.

### Master switches

| Variable | Default | Purpose |
|---|---|---|
| `NMEM_SYMBOLIC_ENABLED` | `0` | The one flag that activates everything below |
| `NMEM_BRIEFING_INCLUDE_SYMBOLS` | `1` | Auto-include hypothesis section in `memory_briefing` |

### LLM backend

| Variable | Default | Purpose |
|---|---|---|
| `NMEM_SYM_VLLM_BACKEND` | _(none)_ | OpenAI-compatible endpoint URL. Without this, generative tools return empty. |
| `NMEM_SYM_VLLM_MODEL` | _(none)_ | Model name at that endpoint |
| `NMEM_SYM_DOMAIN` | _(none)_ | Per-deployment domain hint (e.g. `"pharmacology"`) threaded into LLM prompts and used to load per-domain canonical edge types |

### Storage

| Variable | Default | Purpose |
|---|---|---|
| `NMEM_SYM_DB_DSN` | _(derived)_ | Override DSN. By default nmem-sym derives an asyncpg DSN from nmem's `NMEM_DATABASE_URL`. Set this to point symbol tables at a different DB. |

### Hypothesis shapes (all default on unless noted)

| Variable | Default | Purpose |
|---|---|---|
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_ENABLED` | `1` | Surprise-triggered "what could explain this?" |
| `NMEM_SYM_HYPOTHESIS_MECHANISTIC_ENABLED` | `1` | Fill mechanism metadata for causal edges |
| `NMEM_SYM_HYPOTHESIS_COUNTERFACTUAL_ENABLED` | `0` | "What if X were different?" — opt-in (corpus-bound) |
| `NMEM_SYM_HYPOTHESIS_EXCEPTION_ENABLED` | `1` | Conditions under which rules fail |
| `NMEM_SYM_HYPOTHESIS_ANALOGICAL_COMPLETION_ENABLED` | `1` | Cross-region pattern predictions |

### Closed-loop tuning

| Variable | Default | Purpose |
|---|---|---|
| `NMEM_SYM_HYPOTHESIS_EVIDENCE_THRESHOLD` | `3` | Supporting observations to transition to `grounded` |
| `NMEM_SYM_HYPOTHESIS_REFUTATION_THRESHOLD` | `3` | Refuting observations to transition to `disputed` |
| `NMEM_SYM_HYPOTHESIS_COMPETITION_JACCARD` | `0.7` | Path-node overlap for two hypotheses to be considered competitors |

### Multi-turn extraction (for large source content)

| Variable | Default | Purpose |
|---|---|---|
| `NMEM_SYM_EXTRACT_MULTI_TURN_ENABLED` | `0` | Chunk content by paragraph and extract per chunk |
| `NMEM_SYM_EXTRACT_CHUNK_THRESHOLD_CHARS` | `6000` | Content shorter than this stays single-shot |
| `NMEM_SYM_EXTRACT_CHUNK_MAX_CHARS` | `3000` | Target chars per chunk |

### LLM token budgets

Only worth changing if you hit truncation. All default 512-2048 to keep costs down.

| Variable | Default |
|---|---|
| `NMEM_SYM_EXTRACT_MAX_TOKENS` | `2048` |
| `NMEM_SYM_HYPOTHESIS_PLAUSIBILITY_MAX_TOKENS` | `512` |
| `NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_TOKENS` | `1024` |
| `NMEM_SYM_HYPOTHESIS_SHAPE_MAX_TOKENS` | `512` |

Full env-var list in [configuration.md](../../nmem/docs/configuration.md) once we publish it; for now the source of truth is `src/nmem_sym/config.py`.

## Troubleshooting

**Tools don't appear:**
- Confirm `pip show nmem-sym` finds the package
- Confirm `NMEM_SYMBOLIC_ENABLED=1` is in the MCP server's env block, not just your shell
- Restart the AI tool after changing `.claude.json`

**`memory_hypothesis_stats` returns `{"reason": "nmem-sym not wired"}`:**
- Check the MCP server log for `nmem-sym wiring failed` or `nmem-sym wiring disabled: <reason>`
- Common reasons:
  - `"NMEM_SYMBOLIC_ENABLED not set"` — env var not reaching the process
  - `"Could not derive nmem-sym DSN"` — upgrade nmem to a version with `DatabaseManager.url` (Stage A of nmem v0.7.0) or set `NMEM_SYM_DB_DSN` explicitly
  - `"SymbolGraph.connect failed"` — DB connectivity or migration issue

**`memory_hypothesize` returns candidates with empty `mechanism` / `test`:**
- No vLLM backend configured — set `NMEM_SYM_VLLM_BACKEND` + `NMEM_SYM_VLLM_MODEL`
- The novelty-only fallback path only works for `path_bridge` shape; other shapes need LLM reasoning

**Long extraction responses truncated mid-triple:**
- Raise `NMEM_SYM_EXTRACT_MAX_TOKENS` to your backend's output limit (8192, 16384 depending on model)
- Or enable `NMEM_SYM_EXTRACT_MULTI_TURN_ENABLED=1` for chunked extraction

**Hypothesis section in briefing looks stale:**
- The section is pulled from `bridge.augment_search(query)` — it reflects the graph's current activation for that query. Stale = the graph hasn't been updated since a relevant event happened. Check the nightly dreamstate cycle is running (`nmem consolidation loop started` in the MCP server log).

## Related documentation

- [nmem's mcp-integration.md](../../nmem/docs/mcp-integration.md) — the base MCP server this extends
- [0.7.0-implementation-plan.md](0.7.0-implementation-plan.md) — full design rationale for the MCP integration
- [0.7.0-deployment-note.md](0.7.0-deployment-note.md) — operational notes for existing deployments
- [bringing-the-system-online.md](bringing-the-system-online.md) — the programmatic wiring path (an alternative to MCP)
