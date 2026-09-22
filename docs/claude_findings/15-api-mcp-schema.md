# 15 — External surface: api / mcp_tools / status / migrations (Round 2)

Files: [api.py](../../src/nmem_sym/api.py) (`SymbolGraph` public methods),
[mcp_tools.py](../../src/nmem_sym/mcp_tools.py), [status.py](../../src/nmem_sym/status.py),
[migrate_bootstrap.py](../../src/nmem_sym/migrate_bootstrap.py), `migrations/`, `schema.sql`.
Production consumption judged against nmem agent_core wiring
([nmem mcp/server.py:88](../../../nmem/src/nmem/mcp/server.py#L88), gated on `NMEM_SYMBOLIC_ENABLED=1`).

## Findings

### UNCLOSED LOOP — MED — the explicit prediction-grounding contract API is entirely dead
`SymbolGraph.observe_outcome` ([api.py:758](../../src/nmem_sym/api.py#L758)), `confirm_prediction`
([api.py:808](../../src/nmem_sym/api.py#L808)), `refute_prediction` ([api.py:843](../../src/nmem_sym/api.py#L843))
have **zero callers** in any repo (verified by grep across all four `src/` trees). `self_model.py:718`
even comments "host doesn't call confirm/refute_prediction yet." So predictions can resolve **only**
via the dreamstate embedding scan — the whole 0.4.2 "make the grounding contract explicit" API is
unreachable. (Connects to R1 doc 04's finding that an explicit LLM "refuted" verdict can't reach LTD:
the explicit host path that would carry it is dead too.)

### UNCLOSED LOOP — MED — host plasticity-feedback hooks are dead
`report_useful` ([api.py:437](../../src/nmem_sym/api.py#L437)) / `report_unused`
([api.py:441](../../src/nmem_sym/api.py#L441)) — zero references anywhere in source. The host-driven
"results were used → LTP / traversed-but-unused → LTD" loop is never closed via these; edge
plasticity happens only through the dreamstate/surfacing-ledger credit path. This is the concrete
reason doc 10's "no passive use-it-or-lose-it LTD" observation holds in practice — the API for it
exists but nothing calls it.

### UNCLOSED LOOP — MED/LOW — explicit hypothesis grading dead; assorted dead wrappers
- `confirm_hypothesis` ([api.py:884](../../src/nmem_sym/api.py#L884)) / `refute_hypothesis`
  ([api.py:911](../../src/nmem_sym/api.py#L911)) — no real caller. (Contrast:
  `observe_hypothesis_evidence` [api.py:937](../../src/nmem_sym/api.py#L937) **is** reachable via the
  `memory_hypothesis_evaluate` MCP tool — live.)
- Dead public wrappers (0 production callers): `enrich_with_sensory`, `format_debug`,
  `compare_predictions`, `aembed_batch`, `run_hebbian` (dreamstate calls `run_hebbian_pass` directly),
  `generate_hypotheses` (real path is `hypothesize()`/the cascade).
- **All 8 MCP tools are live** (registered + exposed when symbolic wiring is on); none raises on the
  happy path. No dead MCP tool.

### BUG — LOW/MED — two actively-written tables have no retrofit migration and no lazy-create
`drive_history` (written `self_model.py:2578`, "called synchronously from tick") and
`symbol_coactivations` (written `plasticity.py:323`) are created **only** by `001`/`schema.sql` — no
`CREATE TABLE IF NOT EXISTS` in Python, no retrofit migration. Combined with `migrate_bootstrap`
marking `001` applied on a single `symbol_nodes`-exists check
([migrate_bootstrap.py:39](../../src/nmem_sym/migrate_bootstrap.py#L39)), any DB that predates these
tables being added to `001` (the same in-place-edit pattern that forced migrations 007 + 011 to exist)
would be missing them and the writes would raise. LOW confidence they were added late; the structural
gap is real and unguarded.

### DOC DRIFT — LOW — MCP surface docs are stale
- `memory_hypothesis_list`/status docs ([mcp_tools.py:149,460](../../src/nmem_sym/mcp_tools.py#L149))
  omit the now-live terminal status **`unfalsified`** (D4; `hypothesis.py:2930`), so an agent has no
  documented way to filter for unfalsified rows.
- Header + `register()` docstring say "seven tools" ([mcp_tools.py:4,366](../../src/nmem_sym/mcp_tools.py#L4))
  but **8** are registered (`memory_drive_state` added later). Cosmetic.

## RESOLVED MID-AUDIT (was real, now fixed) — schema.sql temporal-column drift
The R2 agent flagged `schema.sql` as drifted from migration 035 (missing `horizon_at`/`valid_from`/
`valid_until`/`closure_reason` → a fresh manual install would crash on first hypothesis store). At the
time the agent read the file **this was correct.** It was fixed **mid-session** by commit
**9dd1296 "fix(schema): a fresh install needs the temporal columns too"**, which added the four columns
to `schema.sql` ([schema.sql:143-149](../../src/nmem_sym/schema.sql#L143)). My verification ran against
the already-patched tree, so I initially recorded it as a false positive — it wasn't; it was a real
drift that the maintainer resolved concurrently. Now in sync. (Lesson for readers: the repo was under
active development during this audit — always re-check `git log` before trusting a schema finding.)

## Checked clean (no drift)
Lazy-create constants match their migrations for `self_capability_stats`/`self_capability_scoped`
(matches 027 incl. `scope_node_id`), `symbol_relational_edges` (`last_decayed` matches 024),
`symbol_interaction_events`, `symbol_episodes` (additive `ALTER … IF NOT EXISTS`). `owner_normalize.py`
and `person_alias.py` are both consumed in production — not dead.
