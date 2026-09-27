# Bringing the system online

This guide is for callers who have already read [quickstart.md](quickstart.md)
and want to run the full cognitive layer — not just on-demand extraction.

Each subsystem (drives, dreamstate, schema induction, analogies, prediction,
self-model, etc.) has its own design doc. What none of those tell you is the
**wiring** — which call has to be running for which feature to fire, which
flag is an env var vs a Python constant, and what happens silently if a step
is missing.

Applies to `nmem-sym >= 0.4.2`.

> **Diagnostic:** `python -m nmem_sym.status` is the recommended first
> command to run after wiring. It checks every footgun on this page
> against your live DB and reports which subsystems are actually
> producing output. See item 5 below.

## TL;DR

A bare `SymbolGraph` answers `activate()` calls but does nothing in the
background. To get a "living" cognitive layer you need three independent
runtimes going at once:

1. **`mem.start_consolidation()`** — nmem's scheduler. Without this, every
   bridge hook tied to `cluster_on_full_cycle` and `dreamstate_on_nightly`
   is dead code, even though the bridge says it's connected.
2. **`graph.start_dreamstate()`** — nmem-sym's own scheduler. Independent
   of (1). Runs hole detection, hypothesis generation, plasticity, plugin
   hooks at `DREAMSTATE_HOUR_UTC` every day.
3. **`bridge.tick_drives(dt)`** — a loop *your application* has to run
   if you enabled `NMEM_SYM_DRIVES_ENABLED=1`. There is no built-in idle
   tick — drives only advance when you call this.

Forgetting any of these is the most common cause of "I turned the feature
on but nothing happens."

## The three timelines

```
Synchronous (per-call)
  └─ mem.search() / mem.ltm.save()
     └─ bridge.augment_search() / "ltm.saved" hook
        └─ graph.activate() / graph.extract()  ← fires immediately

nmem consolidation (mem.start_consolidation)
  └─ full_cycle (default every 6h)  → registered: "symbol_clustering"
  └─ nightly    (default 03:00 UTC) → registered: "symbol_dreamstate"
        └─ post_dreamstate plugins (prediction, schema, analogy if enabled)

sym dreamstate (graph.start_dreamstate)
  └─ runs at DREAMSTATE_HOUR_UTC (default 03:00 UTC)
     └─ hole detection → exploration → hypothesis generation → Hebbian
        → registered plugin hooks
```

> **Footgun:** `graph.start_dreamstate()` and the bridge's
> `dreamstate_on_nightly` hook will both fire dreamstate cycles if both are
> running, since they're independent. Pick one. The bridge hook is the
> usual choice for production (it runs in lockstep with nmem's nightly
> synthesis); `graph.start_dreamstate()` is appropriate when you're not
> running nmem consolidation at all.

## Minimum viable "alive" boot sequence

```python
import os
import asyncio
from nmem import MemorySystem, NmemConfig
from nmem_sym import SymbolGraph
from nmem_sym.bridge import SymbolBridge, BridgeConfig

# ── Env: opt into the subsystems you actually want ─────────────────────
# All of these default OFF. Set BEFORE importing/constructing the bridge.
os.environ.setdefault("NMEM_SYM_DB_DSN", "postgresql://localhost/mydb")
os.environ.setdefault("NMEM_SYM_VLLM_0", "http://localhost:8000/v1")
os.environ.setdefault("NMEM_SYM_VLLM_MODEL", "Qwen/Qwen3-14B-AWQ")

os.environ["NMEM_SYM_DRIVES_ENABLED"]            = "1"   # see "Drives" below
os.environ["NMEM_SYM_EMOTION_ENABLED"]           = "1"   # requires drives
os.environ["NMEM_SYM_TEMPORAL_AWARENESS_ENABLED"] = "1"  # requires drives
os.environ["NMEM_SYM_SCHEMAS_ENABLED"]           = "1"
os.environ["NMEM_SYM_ANALOGY_ENABLED"]           = "1"
os.environ["NMEM_SYM_SELF_MODEL_ENABLED"]        = "1"

async def main():
    # 1. nmem
    mem = MemorySystem(NmemConfig(
        database_url="postgresql+asyncpg://localhost/mydb",
        embedding={"provider": "sentence-transformers"},
        llm={"provider": "vllm", "base_url": "http://localhost:8000/v1",
             "model": "Qwen/Qwen3-14B-AWQ"},
    ))
    await mem.initialize()

    # 2. SymbolGraph. `domain` is now load-bearing — it gates per-domain
    #    canonical edge type promotion.
    graph = SymbolGraph(
        domain="healthcare",
        edge_types={"treats", "contraindicates", "interacts_with"},
    )
    await graph.connect()  # runs migrations 001-006, loads canonical types

    # 3. Bridge. Every flag here gates a specific hook — see the table below.
    #    (extract_on_ltm_saved default flipped to True in 0.4.2.)
    bridge = SymbolBridge(graph, config=BridgeConfig(
        cluster_on_full_cycle  = True,   # NEEDS mem.start_consolidation()
        dreamstate_on_nightly  = True,   # NEEDS mem.start_consolidation()
        search_augmentation    = True,   # opt-in symbol context for searches
        emit_curiosity_for_hypotheses = True,
    ))
    bridge.connect(mem)

    # 3a. Auto-instantiate env-gated plugins (analogy / schemas / self_model
    #     / procedural / goals). Added in 0.4.2 — before this, the env vars
    #     above only flipped internal flags inside plugin classes that
    #     nothing in the package ever instantiated. Now this single call
    #     wires them all. Idempotent.
    await bridge.initialize_plugins()

    # 4. CRITICAL — without this, hooks (3) registered above never fire.
    consolidation_task = mem.start_consolidation()

    # 5. Your application loop drives the drive system.
    #    (See "Drives need your loop" below — there is no automatic tick.)
    async def drive_loop():
        while True:
            await bridge.tick_drives(dt=1.0)
            await asyncio.sleep(1.0)
    drive_task = asyncio.create_task(drive_loop())

    # ── At this point the system is "alive". ──
    # mem.ltm.save() → triggers extraction
    # nmem nightly   → triggers clustering + dreamstate + plugin hooks
    # your events    → bridge.feed_event() → drives accumulate pressure
    # tick_drives    → drives fire intents → callbacks run

    await asyncio.gather(consolidation_task, drive_task)

asyncio.run(main())
```

### What breaks if you skip a step

| Skipped step | What silently stops working |
|---|---|
| `await graph.connect()` | Everything; `pool` is None |
| `bridge.connect(mem)` | The `ltm.saved` hook + consolidation hooks register **nothing**; bridge state is "not connected" |
| `mem.start_consolidation()` | `cluster_on_full_cycle` and `dreamstate_on_nightly` hooks never fire even though they look connected. Extraction-on-LTM-saved still works (it's tied to a synchronous event, not the scheduler). |
| `bridge.tick_drives()` loop | Drives accumulate pressure from `feed_event` but never fire intents. Emotion and temporal awareness piggyback on this — they also go silent. |
| Setting `domain=` on `SymbolGraph` | Per-domain promoted edge types from `symbol_canonical_edge_types` are not loaded. |

## Trigger → effect reference

What fires each subsystem and what it depends on:

| Subsystem | Fired by | Requires | Default state |
|---|---|---|---|
| Triple extraction | `mem.ltm.save()` when `extract_on_ltm_saved=True`, OR manual `graph.extract()` / `python -m nmem_sym.extract`, OR CLI replay via `python -m nmem_sym.proposals promote` | Bridge connected, vLLM backends configured | bridge flag default: **False** |
| Entity resolution (clustering) | nmem `consolidation.full_cycle` when `cluster_on_full_cycle=True`, OR manual `graph.cluster()` | `mem.start_consolidation()` running | bridge flag default: **True** |
| Dreamstate (bridge variant) | nmem `consolidation.nightly` when `dreamstate_on_nightly=True` | `mem.start_consolidation()` running | bridge flag default: **True** |
| Dreamstate (independent variant) | `graph.start_dreamstate()` background loop | DreamstateScheduler started explicitly | manual opt-in |
| Hypothesis generation | Inside the dreamstate cycle (automatic), OR manual `graph.generate_hypotheses(result)` | Dreamstate has to fire OR you call it directly | see "Dead toggle" below |
| Hebbian shortcut creation | Inside dreamstate cycle, OR manual `graph.run_hebbian()` | Dreamstate has to fire OR you call it directly | follows dreamstate |
| Drives | `bridge.tick_drives(dt)` from your application loop, pressure adjusted by `bridge.feed_event(event)` and `bridge.inject_pressure(...)` | `NMEM_SYM_DRIVES_ENABLED=1`, application calls `tick_drives` | env default: **off** |
| Emotion | Piggybacks on `tick_drives` | drives enabled + `NMEM_SYM_EMOTION_ENABLED=1` | env default: **off** |
| Temporal awareness | Piggybacks on `tick_drives` | drives enabled + `NMEM_SYM_TEMPORAL_AWARENESS_ENABLED=1` | env default: **off** |
| Schema induction | post-dreamstate hook | `NMEM_SYM_SCHEMAS_ENABLED=1` + dreamstate cycle | env default: **off** |
| Analogy engine | post-dreamstate hook | `NMEM_SYM_ANALOGY_ENABLED=1` + dreamstate cycle | env default: **off** |
| Self-model | post-dreamstate hook | `NMEM_SYM_SELF_MODEL_ENABLED=1` + dreamstate cycle | env default: **off** |
| Prediction (causal-forward) | Manual `graph.predict(action)` / `graph.predict_causal(...)`, OR post-dreamstate when `PREDICTION_DREAMSTATE_ENABLED=True` | Plugin instantiated, vLLM if `NMEM_SYM_PREDICTION_LLM_REASONING_ENABLED=1` | mostly manual |
| Procedural memory | post-dreamstate hook | `NMEM_SYM_PROCEDURES_ENABLED=1` + dreamstate cycle | env default: **off** |
| Goals | Manual `graph.decompose_goal(...)` (or equivalent) | `NMEM_SYM_GOALS_ENABLED=1` | env default: **off** |
| Sensory context | Cross-system bridge to `nmem-sym-sensor` | `NMEM_SYM_SENSORY_CONTEXT_ENABLED=1` + separate sensor service | env default: **off** |
| Search augmentation | `bridge.augment_search(query)` returns symbol context for the LLM | `search_augmentation=True` on `BridgeConfig` | bridge flag default: **True** |
| Edge-type proposal capture (v0.4.0+) | Automatic on every extraction when the LLM emits an unknown label | extraction running; nothing else | always on |
| Activation trace persistence (v0.4.1+) | `graph.activate()` attaches a `TraceCollector` and fire-and-forget inserts into `activation_traces`. Read by procedural memory, interoception, and the self-model. | `NMEM_SYM_TRACE_PERSIST_ENABLED=1` (default), sample rate `NMEM_SYM_TRACE_SAMPLE_RATE` (default 1.0) | env default: **on** |

## Drives need *your* loop

If you set `NMEM_SYM_DRIVES_ENABLED=1`, the bridge instantiates a
`DriveAccumulator` but does **not** start a background tick. Pressure
accumulates from events you feed in, but nothing fires intents until you
call `tick_drives`.

Two patterns work:

**A. Dedicated drive task.** Simple, predictable. Tick every second or so.

```python
async def drive_loop(bridge):
    while True:
        intents = await bridge.tick_drives(dt=1.0)
        # intents is a list of DriveIntent — handle if you want manual control
        await asyncio.sleep(1.0)
```

**B. Tick from inside consolidation hooks.** Useful if you want drive
firing rates to track nmem's cadence rather than wall-clock.

```python
async def on_full_cycle(_):
    await bridge.tick_drives(dt=21600.0)  # 6 hours since last tick
mem.consolidation.register_full_cycle_step("drive_tick", on_full_cycle)
```

What generates pressure (drives.py `EVENT_PRESSURE_MAP`):
- `extraction.triple` → -0.05 novelty, +0.02 coherence
- `search.executed` → adjusts competence based on result count
- `plasticity.ltp` → -0.02 coherence
- `dreamstate.complete` → -0.4 coherence, -0.2 novelty
- `self_model.limitation_discovered` → +0.2 competence pressure
- ... (full list in `drives.py`)

Pressure decays over time even if no events come in, but it never
accumulates *passively* — there is no "idle thinking" mode. If your
application is dormant, the system is dormant.

## Drive → emotion → temporal: dependency chain

These three flags are **not** independent:

```
NMEM_SYM_DRIVES_ENABLED=1        ← required for any of the below
    └─ NMEM_SYM_EMOTION_ENABLED=1
    └─ NMEM_SYM_TEMPORAL_AWARENESS_ENABLED=1
```

The bridge logs a warning and silently disables emotion/temporal if you
enable them without drives (`bridge.py:151`, `bridge.py:159`). Worth
grepping your logs after the first boot to confirm what's actually live.

## Configuration parity audit

Some toggles are env vars (set via `os.environ`), some are Python constants
in `config.py` (need a code edit or monkey-patch to change). This is
inconsistent across the codebase. Below is the as-of-0.4.0 state — useful
to know when you can't get a flag to take effect.

### Env-var-controlled (recommended, runtime-changeable)

Subsystem on/off switches are all env vars. Defaults are listed in
[configuration.md](configuration.md). Notable ones:

- `NMEM_SYM_DRIVES_ENABLED`, `NMEM_SYM_EMOTION_ENABLED`,
  `NMEM_SYM_TEMPORAL_AWARENESS_ENABLED`
- `NMEM_SYM_SCHEMAS_ENABLED`, `NMEM_SYM_ANALOGY_ENABLED`,
  `NMEM_SYM_SELF_MODEL_ENABLED`, `NMEM_SYM_PROCEDURES_ENABLED`,
  `NMEM_SYM_GOALS_ENABLED`, `NMEM_SYM_SENSORY_CONTEXT_ENABLED`
- `NMEM_SYM_PREDICTION_LLM_REASONING_ENABLED`, `NMEM_SYM_PREDICTION_CONFOUNDER_DETECTION`
- `NMEM_SYM_TRACE_PERSIST_ENABLED` (default on), `NMEM_SYM_TRACE_SAMPLE_RATE` (default 1.0) — added 0.4.1

### Python-constant toggles (require code edit)

These can only be changed by editing `config.py` or monkey-patching
`nmem_sym.config` *before* the bridge constructs its subsystems:

- `MAX_ACTIVATED_NODES`, `MAX_HOPS`, `TIMEOUT_MS`, `DECAY_FACTOR`,
  `SEED_TOP_K` — activation tuning
- `MERGE_THRESHOLD`, `ALIAS_THRESHOLD` — clustering thresholds
- `LTP_INCREMENT`, `LTD_INCREMENT`, `MYELINATION_THRESHOLD`,
  `LTD_WEIGHT_FLOOR`, `HEBBIAN_MIN_COACTIVATIONS` — plasticity
- `EXPLORATION_*`, `DREAMSTATE_*` — dreamstate scheduler
- `HYPOTHESIS_MIN_HOPS`, `HYPOTHESIS_MIN_NOVELTY`,
  `HYPOTHESIS_MIN_PLAUSIBILITY`, `HYPOTHESIS_MAX_PER_ACTIVATION`
- `PREDICTION_*` — prediction plugin tuning
- `ANALOGY_STRUCTURAL_WEIGHT`, `ANALOGY_SEMANTIC_WEIGHT`,
  `ANALOGY_WEIGHT_WEIGHT`

### Dead toggle (defined but never read)

- **`HYPOTHESIS_AUTO_GENERATE`** (`config.py:79`) — the comment promises
  "opt-in: generate on every activate()" but the constant is never read
  anywhere in the package as of 0.4.0. Setting it to `True` does nothing.
  Hypothesis generation happens either inside the dreamstate cycle
  (automatic) or via explicit `graph.generate_hypotheses(result)`.

When migrating, plan around this: if you want hypotheses produced on
every query, you must call `graph.generate_hypotheses(result)` explicitly
after each `graph.activate(...)`. There is no "always on" mode.

## SymbolGraph API quick reference

One-shot (return immediately):
- `extract(limit, entry_ids, source_table)` — LLM-driven triple extraction
- `activate(query)` — spreading activation; returns `ActivationResult`
- `cluster(dry_run, since)` — entity resolution + alias edges
- `stats()` — graph counts
- LTP/LTD feedback — automatic via the surfacing-credit path (`plasticity.credit_surfacing`, T048/T049): the per-turn participation ledger + echo-back attribution + resolved outcome drive edge LTP/LTD each dreamstate cycle. (The old explicit `report_useful`/`report_unused` API hooks were removed in T082 — dead + superseded by this path.)
- `run_hebbian()` — manual shortcut creation
- `generate_hypotheses(result, use_llm)` — manual hypothesis generation
- `update_hypothesis(id, status, grounded_by)` — lifecycle transitions
- `hypothesis_stats()` — hypothesis counts by status
- `dreamstate_once()` / `dreamstate_session(max_cycles)` — manual cycle/session
- `predict(action)` / `predict_baseline(context)` / `predict_causal(...)` —
  prediction plugin wrappers
- `format_context(result)` — render activation result for LLM injection

Background (return an `asyncio.Task` you must keep alive):
- `start_dreamstate()` — independent dreamstate scheduler loop
- `stop_dreamstate()` — stop the above

There is **no** `start_drives()`, **no** `start_hypothesis_generation()`,
**no** `start_plasticity()`. Drives are application-driven (tick); the
rest run inside dreamstate cycles or on demand.

## Bridge API quick reference

- `connect(mem)` — wire up nmem event hooks (call once after `__init__`). As of
  0.9.1 this also **self-registers the bridge as nmem's cognitive backend**, so
  obligations imposed on nmem (`mem.commitments.impose(...)`) flow here
  automatically. Host apps should drive obligations through nmem — see the nmem
  repo's `docs/upgrading-0.9.md` for the full host-integration flow.
- `feed_event(event)` — push an event into drives + temporal tracker
- `tick_drives(dt)` — advance drives, fire intents, run emotion/temporal
- `inject_pressure(drive_name, amount, reason)` — external pressure
  injection (operator override)
- `augment_search(query)` — return symbol context for an LLM call
- `register_post_dreamstate(name, fn, depends_on)` — plugin hook
- `emotion_state()` — current emotional snapshot or `None`

## Cross-references

Each subsystem also has a dedicated doc. Read those for **what** each one
does; read this one for **when it fires**:

- [cognitive-drives.md](cognitive-drives.md) — drive pressure model, event map
- [dreamstate.md (components/04)](components/04-dreamstate.md) — exploration cycle
- [schema-induction.md](schema-induction.md) — edge pattern discovery
- [analogy-engine.md](analogy-engine.md) — structural matching
- [prediction-plugin.md](prediction-plugin.md) — causal-forward activation
- [sensory-bridges.md](sensory-bridges.md) — sym-sensor integration
- [configuration.md](configuration.md) — full env var table
- [mental-model.md](mental-model.md) — high-level cognitive architecture

## Closing the prediction loop (0.4.2+)

The PredictionPlugin generates predictions about future outcomes and stores
them as `'pending'` in `symbol_predictions`. Every dreamstate cycle, its
`_dreamstate_ground` hook scans pending predictions older than 24h and
searches the nmem LTM for entries semantically similar (cosine >
`NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY`, default 0.7) to the predicted
outcome label. Matches transition the prediction to `'confirmed'`
(LTP applied to causal edges); absence of matches eventually expires it.

**The implicit contract**: the host application must write LTM entries
describing observed outcomes for grounding to find them. Without that
substrate, predictions stay pending forever, `total_resolved=0` after
hundreds of dreamstate cycles, the self-model's domain accuracy stays
empty, and emotion sees `prediction_accuracy=0.5` (chance) as a default.

Three helpers on `SymbolGraph` close this contract:

```python
# Easiest path — host writes the outcome via nmem.ltm.save()
await graph.observe_outcome(
    prediction_id=42,
    outcome_description="The gravity test showed no energy dependence at 1eV",
    mem=mem,  # optional: writes via nmem.ltm.save if provided
)
# Next dreamstate cycle grounds it automatically.

# Or explicit transitions when the host already knows the answer:
await graph.confirm_prediction(prediction_id=42, evidence=[ltm_id_a, ltm_id_b])
await graph.refute_prediction(prediction_id=42, evidence=[ltm_id_c])
```

If grounding rates are too low in your domain (outcomes phrased
differently from the predicted label), lower the threshold:

```bash
export NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY=0.6
```

> **Note (0.5.3+)**: the default is now `0.6` — was `0.7` in earlier
> releases. Deployments that explicitly set the env var are unaffected.

## Closing the hypothesis loop (0.5.4+)

Same shape as the prediction loop above, for hypotheses. Until 0.5.4,
`update_hypothesis_status` existed but nothing in the package ever
called it; every hypothesis stayed `'speculative'` until the 30-day
TTL archival. 0.5.4 closes the gap with both **explicit grading** and
**auto-grounding** in the dreamstate cycle.

**Auto-grounding (default on)**: at the end of every dreamstate
cycle, pending hypotheses older than 24 hours are scanned for LTM
evidence created after the hypothesis. Matches above cosine
similarity 0.6 transition the hypothesis to `'grounded'` and apply
LTP to its path edges. Controlled by:

| Env var | Default | Effect |
|---|---|---|
| `NMEM_SYM_HYPOTHESIS_AUTO_GROUND` | `1` | Enable the dreamstate auto-grounding step. |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_SIMILARITY` | `0.6` | Cosine threshold for LTM matches. |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_MIN_AGE_HOURS` | `24` | Don't ground hypotheses younger than this — gives external observation a chance to land first. |
| `NMEM_SYM_HYPOTHESIS_GROUNDING_TTL_HOURS` | `168` (7 days) | Stop searching for evidence after this window. The 30-day TTL still applies for archival. |

**Explicit grading** — three helpers on `SymbolGraph`, same shape as
the prediction helpers:

```python
# Easiest path — host writes observed evidence; auto-grounding picks it up
# next cycle
await graph.observe_hypothesis_evidence(
    hypothesis_id=42,
    evidence_description="The gravity test result matched the predicted scaling",
    mem=mem,  # optional: writes via nmem.ltm.save if provided
)

# Or explicit transitions when the host already knows the answer
await graph.confirm_hypothesis(hypothesis_id=42, evidence=[ltm_id_a, ltm_id_b])
await graph.refute_hypothesis(hypothesis_id=42, evidence=[ltm_id_c])
```

`confirm` applies LTP to the hypothesis's path edges; `refute`
applies LTD. The dreamstate auto-grounder only confirms (it doesn't
auto-refute on absence — too aggressive). Drivers who need
refutation use the explicit helper.

## Substrate health and `python -m nmem_sym.status`

Five "feedback channels" carry success signals from the substrate up
to the appraiser and self-model:

| Channel | Powered by |
|---|---|
| `symbol_predictions.status='confirmed'` | host calling `observe_outcome` / `confirm_prediction` |
| `symbol_hypotheses.status='grounded'` | hypothesis grounding feedback loop (deferred to 0.5.0) |
| `symbol_edges.myelinated` | `MYELINATION_THRESHOLD` reached via LTP (path activity) |
| `symbol_analogies` row count | analogy plugin firing during dreamstate |
| `activation_traces` row count | `NMEM_SYM_TRACE_PERSIST_ENABLED=1` (default) + `graph.activate()` calls |

When any channel is empty despite activity elsewhere, the appraiser
sees the system as "doing no productive work" → high competence
pressure → eventually anxiety mode. The `multi-deployment-synthesis.md`
doc names this as the root cause of most "system seems alive but
produces nothing" reports.

The diagnostic CLI runs every check:

```bash
python -m nmem_sym.status --db-dsn postgresql://... --domain healthcare
```

Sample output flags `predictions: 200 pending, 0 resolved` with a
pointer to the prediction grounding contract, `analogies: 0 despite
37 schemas` with a pointer to the synthesis doc, `drive_extract: 9
errors, 0 completions` for the bridge-stats accounting bug, and
`emotion: anxiety/avoid` for the feedback-loop doc — every issue D2
hit on first deployment.

Run with `--json` for programmatic consumption (CI gates, monitoring).

## Common foot-guns checklist

After enabling features, **run `python -m nmem_sym.status` first** —
it catches most of these automatically. Then verify each remaining line:

- [ ] Did you call `mem.start_consolidation()`? Bridge connect logs claim
      `cluster=True dreamstate=True` even if you didn't.
- [ ] Did you call `await bridge.initialize_plugins()` after
      `bridge.connect(mem)`? Without this, env-gated plugins (analogy,
      schemas, self_model, procedural, goals) are silently never
      instantiated — `python -m nmem_sym.status` flags this in red.
- [ ] If predictions stay pending forever, are you writing outcome
      descriptions back via `graph.observe_outcome` /
      `confirm_prediction` / `refute_prediction`? See the prediction
      grounding section above.
- [ ] Did you wire a `tick_drives` loop? `drives=True` in the bridge log
      means the accumulator was instantiated, not that it's advancing.
- [ ] Did you set `domain=` on `SymbolGraph`? Promoted edge types under
      that domain don't load otherwise.
- [ ] Are you running *both* `graph.start_dreamstate()` and
      `dreamstate_on_nightly=True`? Pick one — they're independent and will
      both fire.
- [ ] Did you enable emotion/temporal without drives? Bridge will warn and
      silently disable — grep the startup log for "requires drives".
- [ ] Are you expecting `HYPOTHESIS_AUTO_GENERATE=True` to do anything?
      It doesn't. Call `graph.generate_hypotheses(result)` explicitly.
- [ ] After upgrading to 0.4.0, did `await graph.connect()` run? Migration
      006 needs to apply before the proposals + canonical-types tables exist.
- [ ] On 0.4.1+: is procedural memory / interoception silently empty?
      Check `NMEM_SYM_TRACE_PERSIST_ENABLED` (default `1`) and
      `NMEM_SYM_TRACE_SAMPLE_RATE` (default `1.0`) — both readers depend on
      `activation_traces` getting written. `SELECT COUNT(*) FROM activation_traces`
      should grow with each `graph.activate()` call.
