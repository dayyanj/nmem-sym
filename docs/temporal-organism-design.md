# The Temporal Organism — an endogenous "biological clock" for agents

> Status: **Phase 1 SHIPPED** (the clocks; `chronos.py`, migration 043). Phases 2–4 designed here,
> not yet built. Founder brief 2026-09-25.

## Thesis
Reading the clock (`current_time`, the prompt's grounding line) makes time **metadata**. We want time
to be **causal**: a persistent dynamical system, *outside* the LLM, whose state evolves as time passes
and changes what the agent expects, prioritizes, and does — even when nobody talks to it.

    S_t = f(S_{t-1}, Δt, T_wall, events)

The LLM *interprets* temporal state; it never *maintains* it. So a vLLM restart, a model swap, or a
context eviction never resets the clock — the temporal organism lives in the DB and advances by
wall-clock time. `07:14` is not just information the agent can read; the fact that eight hours have
elapsed since something happened has physically changed its internal state.

## Where it lives — and what already exists
nmem-sym is **already a dynamical homeostatic system**, so this is ~70% reuse:
- **Drive engine** (`drives.py`/`drive_registry.py`): explicit `dH/dt` (accumulate/decay with real
  `dt`), time-drift "passive pressures," an event-mode "wake when a pressure crosses threshold"
  scheduler, a 5s background tick that runs with no user (`bridge.tick_drives`), and
  threshold→intent→goal proposal (`create_goal_from_intent`).
- **`temporal.py` (`TemporalAwareness`)**: time-*as-pressure* — silence, staleness, overdue
  predictions. Chronos is its **sibling**, owning the *clocks*; it must not duplicate T1–T4.
- **Persistence pattern**: the maturity store (`bridge._maybe_load/flush_maturity`) — an owner-scoped
  table with once-load / debounced-flush, plus the concern `pressure_saved_at` **downtime-advance**
  idiom (advance state by the true elapsed gap on reload).
- **Prediction-error primitive**: `surprise.py` — a per-key EWMA + z-gate emitting `outcome.surprising`
  → `pending` → `dispatch` (surfaced as a TELL). The template for temporal expectations.
- **Arrival stream**: `symbol_interaction_events(occurred_at, counterpart_ref)` — per-interaction,
  timestamped, principal-keyed.
- **Wake/boot-state**: `continuity.assemble_continuity` — a budgeted **lane** system; a new lane is a
  localized addition. Local wall-clock via `NMEM_LOCAL_TIMEZONE`.

**Chronos = `chronos.py`**, ticked from `bridge.tick_drives`, persisted to `symbol_temporal_state`,
feeding a READ-ONLY temporal-self readout into the boot state. Pure Python; the LLM never maintains it.

## The internal temporal state `S_t`
**Clocks** (a human doesn't collapse time into one):
- **wall** (local, `NMEM_LOCAL_TIMEZONE`) · **monotonic** `dt` (immune to clock corrections)
- **age** = now − `identity_began_at` (time since the persistent identity began; **write-once**)
- **awake** = now − `activation_at` (time since THIS activation; **resets each boot**)
- **interaction** = now − checkpoint `updated_at` (time since the last user; reused from `wake()`)
- **since-consolidation** = now − `last_consolidation_at`
- **circadian phase** from wall time-of-day (+ entrainment offset, P3) · **task clocks** from goals

**Oscillators** (P2) — persistent periodic signals, phase-integrated by monotonic `dt`, entrained by
wall time: circadian 24.2h, ultradian 90m, weekly 7d, exploration 3.7d, reflection 11d;
`C_i = A_i·sin(2π·φ_i)`. Not perfectly synced to wall time — they drift and are entrained (P3).

**Homeostatic time-variables** — REUSE the drive engine (`dH/dt = k_acc − k_dec·R(t)`). Add pressures
only where missing (`consolidation_pressure`). No parallel homeostasis.

## Phasing — "sense + anticipate first" (founder's call)
Behavioral phase-modulation is the *last* phase; a 24/7 server agent must stay responsive.

### Phase 1 — the multi-clock core (SHIPPED)
`chronos.py` + `symbol_temporal_state` (owner PK; `identity_began_at` write-once, `activation_at`,
`last_consolidation_at`, reserved `oscillator_phases`/`circadian_offset`, `saved_at`). Load-once /
flush-debounced in `tick_drives` (maturity pattern); inception seeded from the earliest durable trace
so an existing agent has a real age. A **TEMPORAL SELF** lane in `assemble_continuity`:
```
### Where I am in my own time
- Local time: 08:43 (Asia/Singapore), Friday · morning
- age 9d 12h; awake 0s (this activation)
- last interaction 9h 47m ago    [· last consolidation 6h ago]
```
Sensing-only (no behaviour change). Also structurally hardens date-grounding: "now" + "since-when"
become first-class persisted state, not a value the LLM must remember to fetch. Flag
`NMEM_SYM_CHRONOS_ENABLED`. *Verified live: the row round-trips a restart — age continuous, awake resets.*

### Phase 2 — pressure-based consolidation + oscillators
A `consolidation_pressure` drive accumulates with time-since-`last_consolidation_at` → crosses
threshold → proposes `memory_consolidation` via the existing drive→intent→`_do_dreamstate` path
(mirror `coherence`→dreamstate), **retiring the midnight cron** (`dreamstate.py` `_loop`). Add the
oscillators (persist phase in `oscillator_phases`; advance across downtime from `saved_at`). Coupling
to behaviour stays light here.

### Phase 3 — temporal expectations + entrainment
A learner over `symbol_interaction_events` builds per-(principal, time-bucket) **arrival
distributions** using the `surprise.py` EWMA+z-gate pattern → `symbol_temporal_expectations`. Prediction
error ("expected window passed, no interaction"; "much earlier than usual") emits an
`outcome.surprising`-style event → the pending→dispatch path surfaces it as a TELL ("unusual — haven't
heard from you all day"). Fills "Expected soon" in the readout. **Zeitgebers**: actual arrivals entrain
the `circadian_offset` (`T_internal = T_oscillator + entrainment`), so the agent anticipates a human who
reliably appears at 07:30.

### Phase 4 — full behavioral modulation + temporal memory (deferred)
Oscillators bias drive setpoints (exploration-peak → novelty goals; reflection cycle → consolidation;
circadian trough → conservative), always subordinate to a direct request. **Temporal associative
memory**: a `temporalAssociation(m, t)` term added to retrieval scoring (`search.py` `combined_score`,
mirroring the currently-off `recency_term`) so `R(m)=semantic+importance+recency+temporalAssociation`
— Friday morning eases prior-Friday-morning memories. Memory becomes temporally associative, not merely
timestamped.

## Invariants / safety
- **Persistence over the LLM**: never trust in-memory state across a boot; advance from wall-clock
  `saved_at`. `identity_began_at` is write-once (age never resets).
- **Owner-scoped** (`owner_agent` PK) — one organism per agent; no cross-agent bleed on a shared graph.
- **Default-OFF, fail-open** at every seam; a no-DB / sym-less agent degrades to no temporal self.
- **Responsiveness**: behavioural modulation (P4) never overrides a direct human request.
- **Readout is prose/spans, never raw epochs or scalars** — the LLM interprets, doesn't perform.

## Files
- `chronos.py` (Chronos), `migrations/043_temporal_state.sql`, `config.py` (`chronos_enabled`),
  `bridge.py` (`_maybe_load/flush_temporal`, `tick_drives` hooks, `continuity_inputs.temporal_self`,
  `_do_dreamstate` `note_consolidation`).
- nmem: `continuity.py` (TEMPORAL SELF lane + `_dur_compact`/`_circadian_phase`/`_local_now`),
  `types.py` (`SymContinuityInputs.temporal_self`), `agent_core/runtime.py` (provider passthrough).
- Reuse unchanged: `drives.py`, `temporal.py`, `surprise.py`, `interaction_events.py`, `dreamstate.py`.
