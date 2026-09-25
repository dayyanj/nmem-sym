# The Temporal Organism — an endogenous "biological clock" for agents

> Status: **Phases 1–4 SHIPPED** — P1 clocks; P2 consolidation-from-pressure + oscillators; P3 temporal
> expectations (anticipation); P4a temporal associative memory; P4b oscillator→behaviour coupling. The
> temporal organism is complete. Remaining: the opt-in proactive absence-notice. Founder brief 2026-09-25.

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

### Phase 2 — pressure-based consolidation + oscillators (SHIPPED)
`Chronos.consolidation_pressure(now, interval)` rises in [0,1] with time-since-`last_consolidation_at`
(baseline falls back to `activation_at` so a fresh boot waits an interval). When it reaches 1.0,
`bridge._maybe_dreamstate_on_time` (a tick sibling of `_maybe_dreamstate_on_growth`, cooldown-bounded)
fires `_do_dreamstate` — the same entry the coherence drive + cron use — which stamps
`note_consolidation` (immediate force-flush) so the pressure discharges + persists. So consolidation
arises from accumulated NEED, not a schedule; the midnight cron stays a **backstop** (retire once
proven). Flag `chronos_consolidation_enabled` (default OFF, behaviour) + `chronos_consolidation_interval_s`
(18h). **Oscillators** (`sin(2π·φ)`, wall-anchored + persisted offset) surfaced as slow rhythms
(exploration 3.7d, reflection 11d) in the readout — sensing only (they bias behaviour in P4). *Verified
live: the pressure trigger fired a dreamstate (log), the reset persisted (round-trip), and the readout
shows "memory consolidation fresh; rhythms: exploration peak, reflection low".*

### Phase 3 — temporal expectations (SHIPPED — anticipation as cognition)
`temporal_expectations.py` learns, per (owner, person), a distribution over the LOCAL hour-of-day:
`buckets[hour].days` distinct days with activity → `p(hour) = days/days_active`. NOTE the arrival signal
is a real **human turn** — `symbol_interaction_events` turned out to carry graph-entity engagement, not
human arrivals — so `bridge.record_human_arrival(principal)` is a producer at the chat `_finalize_turn`
(cheap owner-scoped upsert). `anticipation(now)` reads the moment against the pattern and returns
`expected_soon` / `unusual_absence` / `off_schedule` (judged by ARRIVAL hour, not the current hour) /
`peak_hours`. `continuity_inputs` surfaces the primary human's anticipation into the TEMPORAL SELF lane:
"expecting Dayyan around now (their usual time)" · "no sign of Dayyan today — unusual (usually by
~07:00)" · "Dayyan is here earlier than usual today". Flag `chronos_expectations_enabled` (default OFF).
*Verified live: producer wrote a real arrival; the unusual-absence line rendered from a seeded pattern.*

**Deliberately deferred (founder's proactive-message sensitivity):** the "haven't heard from you" note
here is AWARENESS in the boot-state, not an unprompted push. A proactive absence-TELL (via the existing
pending→dispatch judge, rate-limited once/day, its own default-OFF flag) is the opt-in next step.
**Circadian entrainment** (`circadian_offset`) is moved to P4, where the circadian oscillator actually
biases behaviour — entraining a clock nothing yet consumes is orphaned. The learned peak IS the
anticipation signal today.

### Phase 4a — temporal associative memory (SHIPPED)
`hybrid_memory_search` (`search.py`) gains a `temporalAssociation` term: an additive boost for
candidates whose `created_at` time-of-day (circular hour proximity) + day-of-week match now, so
`R(m)=semantic+fts+recency+temporalAssociation` — Friday morning eases prior-Friday-morning memories.
Env `NMEM_TEMPORAL_ASSOCIATION_WEIGHT` (default 0 = OFF → byte-identical SQL); small (0.08 on michelle)
so semantic still dominates. Mirrors the `recency_term` CTE; UTC-vs-UTC hour diff is tz-invariant.
*Verified: math against Postgres, CTE execution, live memory_search on michelle.*

### Phase 4b — oscillator → behaviour coupling (SHIPPED — founder chose full coupling)
Time now biases what the agent DOES — bounded, default-OFF, never touching arbitration ranking, always
subordinate to a direct request (a chat turn answers regardless of phase; this only shapes background
drive pressure):
- **Reflection → consolidation:** `effective_consolidation_interval` — reflection-peak shortens the P2
  interval (consolidate/reflect more on that phase), bounded ±30%.
- **Exploration + household → novelty:** `novelty_passive_factor` scales the NOVELTY drive's passive
  accumulation by the exploration oscillator AND the learned household-active signal, clamped [0.5,1.6]
  — more exploratory at exploration-peak / when the household is active, conservative in their quiet
  hours. The safe lever (accumulation rate), NOT the fragile arbitration ranking.
- **Circadian entrainment, reframed:** realized as `household_activity_level` — p(now-hour) for the
  primary human from the P3 arrival distribution. The real household rhythm IS the zeitgeber, so no
  abstract drifting-oscillator offset is needed. `bridge._apply_temporal_behaviour` applies it each
  tick before arbitration. Flag `chronos_behaviour_enabled` (default OFF).
*Verified live on michelle: bounded + directional (quiet→0.94×, active→1.48×; reflection interval within
±30%), no coupling errors, structurally clamped against runaway.*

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
