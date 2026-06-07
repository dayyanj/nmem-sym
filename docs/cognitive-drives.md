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

## Visualization

The drive system emits two viz event types:

- `drive.state` — every 5 seconds, full pressure map for dashboard display
- `drive.fired` — when a drive triggers an action, with competing drive context

In nmem-viz, these could be rendered as a pulsing brainstem region at the base of the brain — the deeper motivational layer driving everything above.

## File

`src/nmem_sym/drives.py`
