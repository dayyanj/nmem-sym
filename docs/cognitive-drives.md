# Cognitive Drive System

The drive system replaces scheduled triggers (cron-style timers) with homeostatic pressure accumulation. Instead of running dreamstate at 3am UTC because a timer says so, the system runs it because internal coherence pressure has built up from accumulated contradictions, ungrounded hypotheses, or stale knowledge.

## Architecture

```
Events (nmem + nmem-sym + sensory) → pressure adjustments
    ↓
Drive accumulators (5 independent drives)
    ↓ (when pressure > threshold)
Arbiter (winner-take-all)
    ↓
Intent → action (dreamstate, explore, verify, extract, ground)
    ↓
Action completes → pressure drops → system rests
```

## Drives

| Drive | Threshold | Fires | What builds pressure | What relieves it |
|-------|-----------|-------|---------------------|-----------------|
| **coherence** | 0.8 | dreamstate | Contradictions, LTD events, shallow activation, schema gaps | Dreamstate completion, LTP, promotions, schemas |
| **novelty** | 0.7 | explore | Time (passive), staleness, habituation | New triples, journal entries, Hebbian shortcuts, analogies |
| **uncertainty** | 0.9 | verify | Speculative hypotheses, curiosity signals, broken groundings | Grounding confirmations, dreamstate |
| **competence** | 1.0 | extract | Failed searches (0 results), activation timeouts | Successful activations, LTM saves |
| **integration** | 0.8 | ground_sensory | Ungrounded sensory clusters, broken cross-system links | Sensory groundings, cross-modal bindings |

## Properties

**Self-regulating**: After a drive fires and the action completes, the satisfaction reduction drops pressure below threshold. The system naturally stops when needs are met.

**Competing drives**: Multiple drives can exceed threshold simultaneously. The arbiter picks the highest pressure. A cooldown prevents the same drive from firing repeatedly.

**Passive accumulation**: Novelty and coherence pressures grow slowly even without events. The system gets "restless" during quiet periods — mimicking biological boredom.

**Event-driven**: Every event from nmem, nmem-sym, and sensory systems adjusts drive pressures. A failed search pushes competence by +0.15. A successful dreamstate reduces coherence by -0.4.

## Concerns — per-problem pressure (0.8.0)

The five drives above are *global*: every contradiction feeds the same
`coherence` number, and when a drive fires the action re-derives a target
generically. That answers "how unsettled am I overall?" but not "*which*
specific problem needs attention?" — the way a person feels general anxiety yet
still has distinct, individually-weighted worries.

**Concerns** add that missing layer. A concern is object-bound pressure —
`(drive, target, pressure)` — e.g. *coherence about the contradiction between
hypothesis #45 and the graph*. A drive's pressure becomes two parts:

```
drive.total = diffuse  +  saturating_aggregate(its concerns)
              ▲                    ▲
     free-floating          "worry about X, Y, Z"
   (passive, injected,      (one concern per specific problem,
    provenance-less events)  deduped, decays, evicts)
```

- **Routing.** Events that carry provenance (`hypothesis.disputed`,
  `extraction.contradiction`, `self_model.coverage_gap`,
  `temporal.prediction_overdue`, …) send their positive pressure to a specific
  concern instead of the global scalar. Provenance-less events, passive
  accumulation, and injection stay diffuse — so 0.7.0 behaviour is preserved for
  everything that has no specific target.
- **Targeting.** The arbiter picks the winning drive, then its highest-pressure
  concern, and the intent carries that `target`. `explore` activates the
  concern's own node/region; `verify` rechallenges the specific hypothesis via
  the abductive path. Acting relieves *that* concern (resolving it when drained).
- **Curiosity loop.** With `NMEM_SYM_CURIOSITY_CONCERNS_ENABLED=1`, nmem's pending
  curiosity signals are mirrored into concerns; resolving one writes back to
  nmem so the exploration queue is actually consumed.
- **Persistence.** With `NMEM_SYM_CONCERN_PERSISTENCE_ENABLED=1`, native concerns survive
  a restart (`symbol_concerns`), with away-time decay and validate-on-load so
  a problem solved during downtime doesn't reappear.
- **Neglect.** A concern reinforced many times but never acted on is flagged by
  the self-model and boosted, so a chronically out-competed problem still
  eventually gets attention.

Concerns are opt-in (`NMEM_SYM_CONCERNS_ENABLED=1`, requires drives). When off,
the store is never built, `total == diffuse`, and the section above describes
the system exactly.

## Obligation — the extrinsic driver (0.9.0)

The drives above (and their concerns) are all **intrinsic / homeostatic**:
pressure from the system's *own* state, satisfied by restoring its *own*
equilibrium. **Obligation** is the first **extrinsic** driver — an *allostatic,
social* commitment to an external requestor. It lives in its own subsystem
(`extrinsic.py`) and competes with the intrinsic drives through a **meta-arbiter**
rather than being one of them, so the category can evolve independently.

```
Requestor (who, authority)  ── imposes ──►  Obligation (what, by when)
        ▲                                        │
   reliability                pressure = base × authority × urgency × reliability
   track record                        urgency = exp(−remaining/τ)   (exponential near deadline)
        │                                        │
   fulfilled / breached  ◄── missed → grace → breach ──┘

  meta-arbiter each tick:  max intrinsic drive   vs   top obligation × EXTRINSIC_WEIGHT
     · critical obligation preempts the drives
     · self_care_floor guarantees intrinsic (rest/curiosity) cycles regardless of load
```

- **Deadline-driven**: pressure is near-flat until the deadline looms, then rises
  steeply — deadline dread.
- **Goals unification**: imposing an obligation spawns a linked goal (finally
  wiring `symbol_goals.deadline`); goal completion **auto-fulfils** the
  obligation, and a goal in impasse **boosts** its pressure. Advancement rides on
  the existing dreamstate goal machinery.
- **Temperament**: how reliability feeds back is a **personality** (config axes +
  presets `detached` / `conscientious` / `anxious_pleaser` / `burnout_prone`).
- **Felt**: obligation load raises arousal; letting requestors down becomes
  **guilt** (temperament-scaled); reliability is a self-model dimension.
- **Persistent**: commitments + track record survive restart.

Enable with `NMEM_SYM_OBLIGATIONS_ENABLED=1` (requires drives). See
[configuration.md](configuration.md) for the full flag + temperament reference,
and `.dev-notes/0.9.0-obligation-extrinsic-motivation.md` for the design.

## External Pressure Injection

Humans or external systems can inject pressure to direct the system's attention:

```python
bridge.inject_pressure('competence', 0.8, "investigate medication interactions")
bridge.inject_pressure('coherence', 1.0, "too many contradictions in patient data")
bridge.inject_pressure('novelty', 1.0, "explore new treatment protocols")
```

The system doesn't immediately obey — it weighs injected pressure against internal state. If coherence pressure is already 0.9 and you inject 0.3 into novelty, coherence still wins. This is a suggestion, not a command.

## Configuration

All disabled by default. Enable with:

```bash
export NMEM_SYM_DRIVES_ENABLED=1
```

Drive parameters (thresholds, decay rates, cooldowns) are set in `DriveParams` dataclasses. Override by passing custom params to `DriveAccumulator()`.

Per-problem concerns (0.8.0) are separately opt-in on top of drives:

```bash
export NMEM_SYM_CONCERNS_ENABLED=1        # the concern layer
export NMEM_SYM_CURIOSITY_CONCERNS_ENABLED=1      # mirror nmem curiosity signals
export NMEM_SYM_CONCERN_PERSISTENCE_ENABLED=1     # survive restarts (symbol_concerns)
```

See [configuration.md](configuration.md) for the full flag list (floor, cap,
decay, sync cadence, neglect thresholds).

## Visualization

The drive system emits two viz event types:

- `drive.state` — every 5 seconds, full pressure map for dashboard display
- `drive.fired` — when a drive triggers an action, with competing drive context

In nmem-viz, these could be rendered as a pulsing brainstem region at the base of the brain — the deeper motivational layer driving everything above.

## Files

- `src/nmem_sym/drives.py` — drives, arbiter, event→concern routing
- `src/nmem_sym/concerns.py` — the `Concern` / `ConcernStore` layer (0.8.0)
- `src/nmem_sym/extrinsic.py` — obligations, requestors, temperament, the ledger (0.9.0)
