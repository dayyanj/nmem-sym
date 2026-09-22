# 00 — Architecture & the cognitive tick loop (orientation)

_Audit round 1 — code is the source of truth. Written for an engineer picking this up later._

## What nmem-sym is

The symbolic/cognitive layer of the nmem brain. It runs its **own asyncpg pool**
alongside nmem's SQLAlchemy engine (two-pool architecture, see
[mcp_integration.py](../../src/nmem_sym/mcp_integration.py)). It is wired into a host
(nmem's MCP server / agent_core) via `wire_into_mcp()`; it is **agent-agnostic** and
never depends on a channel — the host injects delivery/actuation callables.

## The entrypoint & the heartbeat

- `wire_into_mcp()` ([mcp_integration.py:151](../../src/nmem_sym/mcp_integration.py#L151))
  builds a `SymbolGraph` + `SymbolBridge`, registers MCP tools, and starts the
  **drive tick loop** (`_drive_tick_loop`, [mcp_integration.py:311](../../src/nmem_sym/mcp_integration.py#L311)).
- The loop calls `bridge.tick_drives(dt)` ([bridge.py:2237](../../src/nmem_sym/bridge.py#L2237))
  on a cadence: **timer mode** (fixed `NMEM_SYM_TICK_INTERVAL`, default 1.0s) or
  **event mode** (`acc.wait_next()` — sleep until the next projected pressure
  threshold-crossing, capped at `min_maintenance_interval`).
- Everything the "unconscious" does happens inside `tick_drives`: owner-scope
  normalization, concern/maturity/obligation rehydration, ~10 source-derived
  **projections** (competence, maintain, relational threads, sensory integration),
  temporal awareness, curiosity mirroring, the belief-fall audit, then the
  **meta-arbiter**, then emotion processing + canaries + growth-triggered dreamstate.

## The core decision path (where compute becomes behaviour)

```
event / passive drift  →  drive pressure (+ object-bound concerns)
      →  arbiter picks one winner drive (winner-take-all by arbitration rank)
      →  relief engine selects the action (reconcile / verify / recall / improve_capability / …)
      →  _handle_drive_intent dispatches it
      →  handler reports outcome_strength ∈ [0,1]
      →  pressure is discharged PROPORTIONALLY to what was actually achieved
```

Key files:
- Drive mechanics + arbiter + two-stage relief: [drives.py](../../src/nmem_sym/drives.py)
  (`DriveAccumulator.tick` [L948](../../src/nmem_sym/drives.py#L948)).
- Meta-arbiter (intrinsic drives vs external obligations): `_run_meta_arbiter`
  [bridge.py:2943](../../src/nmem_sym/bridge.py#L2943).
- Intent → action dispatch: `_handle_drive_intent`
  [bridge.py:4735](../../src/nmem_sym/bridge.py#L4735).
- Relief-action selection: [relief.py](../../src/nmem_sym/relief.py) (`select_relief_action`).
- Registry that generates event→pressure, drive→action, concern maps:
  [drive_registry.py](../../src/nmem_sym/drive_registry.py).

## Default gate state (out of the box)

From [config.py](../../src/nmem_sym/config.py). These decide which loops are even live:

| Gate | Default | Effect |
|------|---------|--------|
| `drives_enabled` | **on** | tick loop runs |
| `drives_relief_engine` | **on** | deliberative action selection (not the static map) |
| `drives_honest_discharge` | **on** | relief scaled by real outcome |
| `drives_maturity_schedule` | **on** | setpoints modulated by developmental stage |
| `drives_affective_integrity` | **on** | guilt/self-deception/reckon fork |
| `drives_contract_competence` | **on** | competence concern from `self_capability_stats` |
| `self_capability_enabled` | **on** | per-capability success stats |
| `drives_wake_mode` | `timer` | fixed poll (event mode opt-in) |
| `companion_mode` | **off** | entire relational lane inert (social drive not constructed) |
| `metacog_enabled` / `metacog_recommend_mode` | **off** / `off` | control directives computed but not applied |
| `maintain_drive_enabled` | **off** | actuator-availability drive not constructed |
| `obligations_enabled` | **on** | deadline commitments (meta-arbiter active) |

**Consequence for anyone reading logs/DB:** if `companion_mode`, `metacog`, or
`maintain` look "dead," that is by design — they are gated off by default. Findings
that depend on those gates say so explicitly.

## How the "outward" loop closes

Several drive actions do NOT do their real work inside nmem-sym — they are stubs that
emit a viz event and report `strength=0.0`, deferring the real work to a **host handler**
subscribed via `drives.on_intent(...)`, which later calls `bridge.discharge_drive()`:
- `communicate` / `socialize` / `ground_sensory` — `HOST_ACTUATED_ACTIONS`
  ([drive_registry.py](../../src/nmem_sym/drive_registry.py), `build_host_actuated_actions`).
- Anything listed in `drives_outward_actions` (empty by default).

In the **nmem agent_core deployment** these host handlers exist and close the loop:
- comms loop registered at [nmem `runtime.py:612`](../../../nmem/src/nmem/agent_core/runtime.py#L612)
  → `comms.on_intent` ([nmem `comms.py:82`](../../../nmem/src/nmem/agent_core/comms.py#L82)).
- experiential sink discharges via `bridge.discharge_drive()`
  ([nmem `actuation.py:89`](../../../nmem/src/nmem/agent_core/actuation.py#L89)).
- metacog recs applied to `reasoning_effort`
  ([nmem `chat.py:508`](../../../nmem/src/nmem/agent_core/chat.py#L508)).

**Deployment fact (confirmed):** nmem-sym **always** runs behind the nmem agent_core host and is
**never** run standalone. So every "dead consumer / unwired producer" finding in this round is
judged against agent_core's *actual* wiring — if agent_core doesn't call a `bridge.record_*`
producer or a dispatch entrypoint, that loop is genuinely dead in production; there is no other host
that might close it. For the host-actuated drives above, agent_core *does* wire comms + the
experiential sink, so `communicate`/`socialize` close; `ground_sensory` only closes when sensory is
enabled. Findings that are dead precisely because agent_core doesn't wire them
(deference/delegation producers, the dispatch delivery path, metacog levers beyond
`reasoning_effort`, scoped-competence `scope_node_id`) are therefore **host-side wiring gaps to fix
in nmem agent_core**, not nmem-sym bugs.

## Findings docs

Round 1:
- `01-drives-arbiter.md` — the core loop (this is the strongest part of the system)
- `02-metacognition.md` — control directives; partial actuation
- `03-hypothesis.md` — formation / verification / falsification
- `04-prediction-surprise-appraisal.md`
- `05-self-model-capability.md`
- `06-goals-planning.md`
- `07-extraction-consolidation-dreamstate.md`
- `08-relational.md`

Round 2:
- `10-activation-plasticity-graph.md` — the substrate (fully closed; healthy)
- `11-procedural-skills.md` — skills/procedures reinforcement
- `12-affect-regulation.md` — interoception / appraisal / regulation / emotion
- `13-temporal-worldmodel-reward.md` — temporal awareness / world model / surprise
- `14-drive-economics.md` — concerns / backoff / gain-budget (healthy)
- `15-api-mcp-schema.md` — external surface + schema integrity

Round 3:
- `16-dreamstate-orchestration.md` — the offline cycle sequencing (healthy) + mid-audit code-move note
- `17-concurrency-transactions.md` — two-pool races / tick-vs-host state (no corruption race; 1 latency caveat)
- `18-planning-remedy-failures.md` — goal-execution & failure-handling internals
- `19-relational-internals.md` — consolidator / surface / attunement / budget maths
- `20-embedding-sensory-interoception-sql.md` — embedding guarding, integration state machine, signal SQL
- `21-mcp-viz-status-surfacing.md` — MCP tools / viz / surfacing-echo loop

Round 4 (the **nmem HOST** / agent_core that drives nmem-sym — fixes are in the `nmem` repo):
- `22-host-bridge-wiring-lifecycle.md` — how the host wires the bridge + drives the tick
- `23-host-loop-closure-synthesis.md` — **capstone scorecard**: which sym hooks the host actually calls
- `24-host-feedback-writeback.md` — outcome reporting back to sym (pursuit closed; chat/skills not)
- `25-host-comms-delivery.md` — utterance delivery / social discharge (bypasses sym dispatch)
- `26-host-perception-enrichment.md` — does surfaced context reach the LLM (yes; two coupling bugs)

Round 5 (the **nmem CORE substrate** below agent_core — fixes are in the `nmem` repo):
- `27-nmem-commitments-relational-bootstrap.md` — why the relational lane is starved (root cause)
- `28-nmem-skills-lifecycle.md` — skills reward never reaches ranking
- `29-nmem-ltm-search-substrate.md` — LTM save/recall; the metadata-contract gap; recall ignores salience
- `30-nmem-trust-conflicts-cognitive.md` — belief revision runs; trust + deja-vu are dead by default
- `31-nmem-hive-delegation-peer.md` — multi-agent owner-scoping (concern-prune + failure splits)

- `99-index.md` — ranked cross-cutting summary (all rounds)
