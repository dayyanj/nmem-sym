# `activation_traces` is never written

A small but consequential gap in `nmem-sym 0.4.0`: the `activation_traces`
table has full schema, has a `TraceCollector` class to build entries, has
multiple consumers reading from it, and has no writer anywhere in the
package. The persistence path is missing.

Applies to `nmem-sym 0.4.0`.

## What exists vs. what doesn't

Reading the source (and confirming by grep):

| component | exists? |
|---|---|
| `CREATE TABLE activation_traces` in `schema.sql` / `migrations/001` | ✓ |
| `TraceCollector(ActivationObserver)` class in `self_model_types.py` | ✓ |
| `observer=None` parameter on `spread_activation()` in `activation.py` | ✓ |
| `procedural.py` SELECTs from the table (pattern compilation) | ✓ (3 sites) |
| `interoception.py` SELECTs from the table (drive analysis) | ✓ |
| `self_model.py` SELECT COUNT(*) from the table | ✓ |
| `INSERT INTO activation_traces` **anywhere in nmem-sym** | ✗ |
| `graph.activate()` passing an observer into `spread_activation` | ✗ |

Verification:

```bash
grep -rn "INSERT INTO activation_traces" /mnt/nas_projects/apps/nmem-sym/src/
# returns nothing in 0.4.0
```

## Consequences

1. **Procedural memory can never produce a procedure.** `procedural.py:174
   _scan_activation_traces` queries the empty table for repeated patterns,
   finds none, returns no `PatternGroup`s, and no procedure compilation
   runs. `symbol_procedures` stays empty regardless of how many
   `graph.activate()` calls fire or how much dreamstate runs.

2. **Interoception loses a signal.** `interoception.py:196` reads historical
   activation patterns to inform drive-state analysis. With the table
   empty, it falls back to whatever defaults the no-data path produces.

3. **Self-model snapshot has a blank trace section.** `self_model.py:1087`
   uses `SELECT COUNT(*) FROM activation_traces` as a "have we observed
   ourselves traversing the graph?" signal. Always returns 0.

4. **The integration guide's "tick + activate → drives accumulate" loop
   works** — drives DO fire from `feed_event` and `tick_drives`. What
   doesn't work is the *self-observational* layer that turns activation
   history into procedural knowledge.

## How I found this

Wired the full v0.4.0 cognitive suite in a downstream project
(physics-advisor), drives + emotion + temporal awareness all firing, ~25
`graph.activate()` calls per cycle, `symbol_coactivations` growing to
~7,500, `symbol_hypotheses` to ~390 — and `activation_traces` stayed at
exactly 0 across multiple multi-hour stress runs. Grep was the next
step. Reported with high confidence — the writer genuinely isn't there.

## Suggested fix (writer side)

Either:

**(A) Add the writer to `spread_activation`** — at the end of activation,
construct a `TraceCollector`-style payload from the `ActivationResult`
and `INSERT`. Cheap and pulls every caller along automatically.

```python
# at the end of spread_activation, before return:
if persist_trace:  # gated on config flag, ON by default
    await pool.execute(
        """INSERT INTO activation_traces
           (query_text, trace_data, path_diversity, dead_end_count,
            hops_reached, total_nodes)
           VALUES ($1, $2::jsonb, $3, $4, $5, $6)""",
        query_text,
        json.dumps(result.to_trace_dict()),
        result.path_diversity if hasattr(result, 'path_diversity') else 0.0,
        result.dead_end_count if hasattr(result, 'dead_end_count') else 0,
        result.hops_reached,
        result.total_nodes,
    )
```

**(B) Wire `TraceCollector` as the default observer and have
`SelfModelPlugin` persist on completion.** Slightly more architecturally
clean — keeps activation logic out of the I/O path, lets the self-model
own the persistence. Trade-off: requires `SELF_MODEL_ENABLED=1` for
activation_traces to populate (currently they're independent subsystems).

I'd lean **(A)** because procedural memory and interoception both read
the table regardless of whether the self-model is enabled. Making
persistence dependent on `SELF_MODEL_ENABLED` would mean
`PROCEDURES_ENABLED` is silently a no-op unless the self-model is also
on. (A) makes the table a foundational substrate that anyone can read.

## Suggested fix (config flag)

Either way, gate the writer on a new env flag — e.g.
`NMEM_SYM_PERSIST_ACTIVATION_TRACES` defaulting `1`. Lets benchmarks
or tests disable it for clean runs and matches the pattern other
optional persistence has (e.g. `RECORD_TRAVERSALS = True` in
`config.py`).

## Workaround for downstream consumers

Until a writer ships, callers that need procedural memory or
interoception's full signal can wrap `graph.activate()` themselves:

```python
async def activate_and_persist(graph, query):
    result = await graph.activate(query)
    await graph.pool.execute(
        """INSERT INTO activation_traces
           (query_text, trace_data, path_diversity, hops_reached, total_nodes)
           VALUES ($1, $2::jsonb, $3, $4, $5)""",
        query,
        json.dumps({"activated_nodes": [n.label for n in result.activated_nodes]}),
        0.0,  # path diversity not available without TraceCollector observer
        result.hops_reached,
        result.total_nodes,
    )
    return result
```

This is a stopgap — the trace shape is much thinner than what a
`TraceCollector` would produce, which limits what procedural memory can
infer. Better to fix upstream.

## Cross-references

- `triple-extractor-findings.md` — first physics-advisor follow-up
  (proposals-not-persisted has now landed in 0.4.0, ✓)
- `bringing-the-system-online.md` — the integration guide that flags
  what depends on what. This finding is a footnote on
  "Subsystems whose preconditions are met but stay quiet anyway."
