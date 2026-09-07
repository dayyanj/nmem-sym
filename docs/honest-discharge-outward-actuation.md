# Honest discharge for outward-actuated drives — design

**Status:** SHIPPED + live-verified 2026-09-07 (nmem-sym `59681c6`, michelle `ba5961c`; founder-approved
defaults: `internal_action_credit=0.0`, binary `verified→1.0`). **Written:** 2026-09-07.

> **Live verification (michelle, 2026-09-07):** with `DRIVES_OUTWARD_ACTIONS=explore`, explore fired
> at novelty pressure 0.720 and pressure did NOT drop (next tick 0.820 — internal handler credits 0.0,
> retains pressure); a verified pursuit then logged `Drive discharged by host work: novelty
> (strength=1.00). Now: 0.779` (1.180→0.779), correlating with `pursued goal #146 -> achieved`. That
> discharge log never appeared before the change. Pressure now tracks real outward research, not
> internal ticks — the inverse of prior behavior. One discharge per verified pursuit; no double-discharge.
> Side-observation (separate concern): emotion "approach mode" injects novelty +0.10 every 5 s (+1.2/min),
> which now dominates the pressure curve — worth a look independent of this change.

**Validated by:** michelle-ai native-vs-bespoke sweep (Test 1) + dual review of the nmem-act
adapter (codex finding #3). **Blast radius:** nmem-sym core — DJ-AI depends on it, so the change
is **default-off / byte-identical** until an agent opts in.

## The gap

A1 honest discharge (`NMEM_SYM_DRIVES_HONEST_DISCHARGE`) already gates relief on *real* outcome:
`Drive.relieve(outcome_strength)` drops `satisfaction × outcome_strength`, and
`_handle_drive_intent` returns a `strength` the accumulator uses. Two intent actions already
defer to a host handler by reporting `strength = 0.0` under honest discharge:

- `communicate` — "real speech is host's job" (`bridge.py:2028`)
- `ground_sensory` — "bridge stub does no real grounding" (`bridge.py:2010`)

But `explore` (the action the **novelty** drive fires) does **not**:

```python
elif action == 'explore':
    ok = await self._safe("drive_explore", self._do_exploration(target))
    # strength stays None  → "fully handled" → relieve(1.0) → FULL discharge
```

`_do_exploration` does real *internal* work (spreading activation over the targeted node/region),
so returning `None`→1.0 is defensible **when internal activation is all "explore" means**. It is
wrong when the agent *also* actuates the drive **outward** for real:

michelle actuates novelty→explore as **live web research** via her nmem-act pursuit loop. That is
a second, parallel loop. The internal `_do_exploration` fully relieves novelty on every drive wake
regardless of whether her real outward research succeeded — so her actual outcome is decorative.
This is exactly codex #3: her nmem-act outcome sink cannot honestly gate the drive, because
(a) `record_action_outcome` doesn't discharge at all (it records the episode + surprise appraisal),
and (b) even a correct host `discharge()` call would be moot — the internal path already relieved
novelty to zero pressure between pursuits.

Net: for an agent with an outward actuator on a drive, honest discharge is **not** honest — the
internal handler self-satisfies the need the outward work was supposed to earn.

## Design

Two pieces. Both no-ops unless the agent opts in.

### 1. nmem-sym: let a drive action defer to an outward host actuator (config-gated)

New settings (defaults preserve today's behavior exactly):

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `NMEM_SYM_DRIVES_OUTWARD_ACTIONS` | `set[str]` (csv) | `∅` | Drive actions the host actuates outward. When honest discharge is on and `action ∈` this set, the internal handler credits only `internal_action_credit` and defers the rest to the host's `discharge()`. |
| `NMEM_SYM_DRIVES_INTERNAL_ACTION_CREDIT` | `float` | `0.0` | Relief the *internal* handler still claims for an outward action (its own real side-effect — e.g. `_do_exploration`'s graph activation). `0.0` = mirror the existing `communicate`/`ground_sensory` pattern; a small value (~0.2–0.3) reflects that internal exploration is partial progress and avoids pinning pressure at the cap between outward completions. |

In `_handle_drive_intent`, generalize the existing `strength = 0.0` idiom: after the action runs
successfully, if `config.settings.drives_honest_discharge and action in outward_actions`, set
`strength = internal_action_credit`. `communicate`/`ground_sensory` keep their explicit `0.0`
(equivalently, ship them as members of the default `outward_actions` — see back-compat). The
internal work (`_do_exploration`, etc.) **still runs** — this only changes how much it *relieves*.

### 2. The host closes the loop via the existing `discharge()` — not `record_action_outcome`

The host-facing A1 method already exists: `SymbolBridge.discharge(drive_name, outcome_strength)`
(→ `drives.discharge`, `drives.py:689`) relieves the drive by the real outcome and resolves the
top concern. michelle's nmem-act outcome sink must call **this** after a verified pursuit — keyed
on the proposal's `source="drive:<name>"`:

```python
# in the nmem-act outcome sink, after computing `verified`:
if proposal.source.startswith("drive:") and verified:
    await bridge.discharge(proposal.source.split(":", 1)[1], outcome_strength=1.0)
# a non-finding (verified False) discharges nothing → pressure persists, need re-fires
```

`record_action_outcome` stays as-is (episode + procedure plasticity + surprise appraisal); it was
never the discharge path. This corrects the codex #3 misattribution at the seam it belongs.

### Timing / accumulation (why this is honest, not just deferred)

Internal explore and outward pursuit are **not** two handlers of one intent resolved together —
they are separate `relieve()` calls at different times: the internal credit (small) on each wake,
the outward outcome (the bulk) minutes later when the sandbox session verifies. Between pursuits,
novelty pressure stays elevated (only the small internal credit bleeds it) — which is *correct*:
an unsatisfied curiosity drive should stay hungry until real knowledge lands. michelle runs
`DRIVES_WAKE_MODE=event`, so an elevated-but-unrelieved drive doesn't spin a 5 s timer; it wakes on
projected pressure. (An agent on `timer` mode with credit `0.0` and no outward actuator would pin —
which is precisely why outward-actuation is opt-in per action.)

## Back-compat / rollout

- **DJ-AI and every current agent:** `outward_actions = ∅` → `explore` still returns `None`→1.0,
  byte-identical. No behavior change until opt-in.
- **`communicate`/`ground_sensory`:** keep their inline `0.0` OR migrate them into the default
  `outward_actions` set with `internal_action_credit=0.0` — same result, one code path. (Migration
  is optional and should be a separate, separately-reviewed change so this one stays additive.)
- **michelle:** set `NMEM_SYM_DRIVES_OUTWARD_ACTIONS=explore` (+ optionally a small
  `INTERNAL_ACTION_CREDIT`), and add the `discharge()` call to her nmem-act sink. Validate:
  novelty pressure should rise while goals are queued and drop **on verified pursuit completion**,
  not on internal ticks — the inverse of today.

## Acceptance / verification

1. **Unit (nmem-sym):** with honest discharge on and `outward_actions={explore}`, a successful
   `explore` intent relieves exactly `satisfaction × internal_action_credit` (not full); with
   `outward_actions=∅` it relieves full (regression guard for DJ-AI).
2. **Live (michelle):** correlate `drive_history` novelty pressure against pursuit resolutions —
   discharge steps should line up with `pursued goal … -> achieved`, and a run of non-findings
   should leave pressure elevated. Contrast against the current trace (pressure sawtooths on the
   internal tick, decoupled from real outcomes).
3. **No double-discharge:** confirm internal credit + outward `discharge()` never exceed one
   satisfaction unit for a single earned outcome (credit is small; outward is gated on `verified`).

## Open questions for review

- Default `internal_action_credit`: `0.0` (strict, matches communicate/ground_sensory) vs `~0.2`
  (reflects that internal activation is genuine partial progress)? Leaning `0.0` for the core
  default, with michelle free to set a small credit.
- Should `discharge()` accept the proposal's `utility`/`info_gain` to scale `outcome_strength`
  proportionally (partial-credit findings), rather than binary verified→1.0 / else→0.0?
