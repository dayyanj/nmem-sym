# 01 — Drives, arbiter & intent handlers (the behavioural-change core)

Files: [drives.py](../../src/nmem_sym/drives.py), [drive_registry.py](../../src/nmem_sym/drive_registry.py),
[relief.py](../../src/nmem_sym/relief.py), [drive_backoff.py](../../src/nmem_sym/drive_backoff.py),
[concerns.py](../../src/nmem_sym/concerns.py); dispatch in [bridge.py](../../src/nmem_sym/bridge.py)
(`_run_meta_arbiter`, `_handle_drive_intent`).

## Verdict: this is the strongest, most tightly-closed loop in the system.

The pressure → intent → action → **outcome-gated** discharge cycle is honest and
correct. Relief is deferred until a handler completes without raising
([drives.py:119](../../src/nmem_sym/drives.py#L119) `relieve`,
[bridge.py:4942](../../src/nmem_sym/bridge.py#L4942)); a no-op reports `strength=0.0`
and the pressure survives; a crash re-raises and defers relief entirely. The
two-stage (start-payment + settle-on-completion) relief with in-flight guards
([drives.py:1071-1287](../../src/nmem_sym/drives.py#L1071)) is well-reasoned and
guards against duplicate outstanding work. **Learning closes:** per-drive
discharge-success EWMA (`_record_discharge` → `_discharge_ewma`) feeds
`_arbitration_cap` via `maturity_adjusted_setpoint`
([drives.py:772](../../src/nmem_sym/drives.py#L772)), which changes which drive wins
arbitration — for every drive that has a setpoint (novelty, communication, social,
competence, coherence, integration, uncertainty, maintain; see
[drive_registry.py:54-153](../../src/nmem_sym/drive_registry.py#L54)).

## Findings

### LEARNING / UNCLOSED (LOW) — discharge EWMA is dead for drives with no setpoint
`_record_discharge` records `_discharge_ewma[name]` for **every** drive
([drives.py:802](../../src/nmem_sym/drives.py#L802)), but `_arbitration_cap` returns
early (`return drive.params.max_pressure`) whenever `setpoint_for(name) is None`
([drives.py:766-767](../../src/nmem_sym/drives.py#L766)) — before the EWMA is ever
read. So for any drive without a registered setpoint (e.g. `rest`, `curiosity`,
`failure`), the success EWMA is computed and stored but never influences behaviour.
Not a bug — those drives just don't participate in maturity modulation — but the
signal is a dead-end for them. Confirm the intended drive→setpoint coverage; if a
drive *should* mature, it needs a setpoint resolver.

### CORRECTNESS DEPENDENCY (MED) — host-actuated drives are silent no-ops without a host subscriber
`communicate`, `socialize`, `ground_sensory` (and anything in `drives_outward_actions`,
empty by default) are `HOST_ACTUATED_ACTIONS`: the bridge stub emits viz + returns
`0.0` ([bridge.py:4870-4892](../../src/nmem_sym/bridge.py#L4870)), so under honest
discharge (default on) the **only** real relief is a host handler calling
`bridge.discharge_drive()`. If the deployment does not register that handler, the
drive fires every cooldown forever with zero behavioural effect. In the nmem
agent_core deployment the handlers exist (comms loop, experiential sink) so the loop
closes; **a standalone nmem-sym deployment silently drops these**. This is not
enforced anywhere in nmem-sym — worth a healthcheck warning ("drive X fires but no
handler ever discharges it"). See `04...`/`08...` for the specific comms/social paths.

### CORRECTNESS (LOW) — `no_handlers → full discharge (1.0)` is a latent trap
[drives.py:1184-1185](../../src/nmem_sym/drives.py#L1184): when *zero* intent handlers
are registered, a fired drive is relieved at strength 1.0 (backward-compat: the caller
is assumed to consume the returned intents). In the real bridge deployment
`_handle_drive_intent` is always registered ([bridge.py:649](../../src/nmem_sym/bridge.py#L649)),
so this branch is dead in production. But if any future wiring path constructs a
`DriveAccumulator` and ticks it without registering a handler (e.g. a test harness or
a partial embed), **every drive fully self-discharges every cooldown** — pressures look
healthy while nothing is happening. Low severity because current callers all register a
handler; flagged so it isn't reintroduced.

### OBSERVATION (informational) — the `_damped` pseudo-drive & omission-guilt path is subtle but self-consistent
The motivated-reasoning fork (damp a contradiction at intake → mature to guilt via
recurrence [Loop 2e] or belief-fall [Loop 2f, `_audit_damped_stamps`
[bridge.py:2423](../../src/nmem_sym/bridge.py#L2423)]) is intricate and depends on
`drives_affective_integrity` + `drives_omission_guilt`. The revalidation guard
([bridge.py:2472-2473](../../src/nmem_sym/bridge.py#L2473)) correctly prevents
double-charging when the fetch suspended. No defect found; noted as an area where a
future change could easily desync the stamp lifecycle — it has no automated
end-to-end assertion visible for the belief-fall path.

## What I verified (so the next engineer trusts the above)
- `on_intent(self._handle_drive_intent)` registered unconditionally in
  `SymbolBridge.connect` — [bridge.py:649](../../src/nmem_sym/bridge.py#L649).
- Setpoint coverage — [drive_registry.py:54-160](../../src/nmem_sym/drive_registry.py#L54).
- Discharge → EWMA → setpoint chain — `_record_discharge`
  [drives.py:802](../../src/nmem_sym/drives.py#L802) → `_arbitration_cap`
  [drives.py:772-776](../../src/nmem_sym/drives.py#L772).
- Host discharge path — `discharge()` [drives.py:652](../../src/nmem_sym/drives.py#L652),
  called from nmem [actuation.py:89](../../../nmem/src/nmem/agent_core/actuation.py#L89).
