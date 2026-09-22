# 14 — Drive economics: concerns / backoff / gain-budget (Round 2)

Files: [concerns.py](../../src/nmem_sym/concerns.py) (object-bound concern store),
[drive_backoff.py](../../src/nmem_sym/drive_backoff.py) (Law-5 retry backoff),
[gain_budget.py](../../src/nmem_sym/gain_budget.py) (offline-op yield budgeting).

## Verdict: largely well-closed. No HIGH defect; the backoff/budget learning loops work.

- **Gain budget — closed & working.** `should_run_op` genuinely skips work (hypothesis generation
  [dreamstate.py:911](../../src/nmem_sym/dreamstate.py#L911), postmortem [bridge.py:6846](../../src/nmem_sym/bridge.py#L6846));
  recovery reverses it via warm-up, forced re-measurement after `_MAX_SKIPS`, unmeasured fail-open,
  and the basis-change EWMA replace. (Only crack is B2 below.)
- **Recall & competence backoff — closed & working.** `no_match` suspends firing; `surfaced`/
  verified-recovery clears the ledger; elapsed rows drop out of `load_suspensions`; `active_targets`
  clears capabilities that recovered while the process was down. In-flight guards auto-expire
  ([concerns.py:139](../../src/nmem_sym/concerns.py#L139)) — can't stick forever.
- **Neglect loop — closed.** `times_acted` (bumped on every dispatch incl. 0-outcome) read live by
  `analyze_concern_neglect` ([self_model.py:1876](../../src/nmem_sym/self_model.py#L1876)) which boosts
  reinforced-but-never-acted concerns.
- **Backoff maths verified off-by-one-free** (`base*2^(n-1)`, `LEAST(count,40)` guard); guard timing
  uses `monotonic`, suspension uses wall-clock — consistently.

## Findings

### BUG — MED — `scale_all` / `decay_all` bypass the R5 contract-isolation eviction guard
`relieve` ([concerns.py:415](../../src/nmem_sym/concerns.py#L415)), `resolve`
([concerns.py:431](../../src/nmem_sym/concerns.py#L431)), and `_enforce_cap`
([concerns.py:598](../../src/nmem_sym/concerns.py#L598)) all guard eviction with `not c.is_contract`.
But `scale_all` ([concerns.py:343](../../src/nmem_sym/concerns.py#L343)) and `decay_all`
([concerns.py:511](../../src/nmem_sym/concerns.py#L511)) evict with a bare
`if c.pressure <= self._floor and not c.acting: self._concerns.pop(...)` — **no `is_contract`
check**. The `resolve` docstring explicitly claims the store boundary "protects against a missed site,
unlike guarding each caller" — but these two are exactly such missed sites: they can silently delete
a contract concern (recall/competence) that R5 says only the contract may move. **Latent today**
because backed-off contract concerns are `suspended` (both funcs skip suspended) and non-suspended
recall/competence concerns are re-derived every tick — so no need is currently stranded, but the
stated invariant is incomplete and a future change could expose it.

### UNCLOSED LOOP — MED — uncertainty backoff is durably written but never re-read (lost on restart)
`_settle_uncertainty_backoff` ([bridge.py:6112](../../src/nmem_sym/bridge.py#L6112)) writes the durable
`drive_backoff` row and stamps `c.suspended_until` in memory, but (a) no `load_suspensions`/refresh
exists for `drive='uncertainty'` — `load_suspensions` is called only for `recall`
([bridge.py:1622](../../src/nmem_sym/bridge.py#L1622)) and `competence`
([bridge.py:1692](../../src/nmem_sym/bridge.py#L1692)); and (b) `suspended_until` is omitted from
`Concern.to_row`/`from_row` ([concerns.py:166-196](../../src/nmem_sym/concerns.py#L166)). So the durable
ledger is consulted only at write time. After a restart the uncertainty concern rehydrates
firing-eligible, re-fires `verify` (a grounding/LLM cost) once, then re-records `no_match` and
re-suspends. Direction is safe (self-heals, and advances the D4 give-up counter) but it defeats the
contract's purpose across restarts. Recall/competence avoid this by reloading every tick; uncertainty
should too.

### UNCLOSED LOOP — LOW — `concern_signals()` doesn't exclude suspended concerns
`concern_signals` ([concerns.py:352](../../src/nmem_sym/concerns.py#L352)) summarises live
uncertainty/coherence for the metacog controller ([metacog.py:371](../../src/nmem_sym/metacog.py#L371))
with no `is_suspended` filter. A backed-off concern is held at *full* pressure (decay skips it), so a
parked/ungroundable target still drives the controller's uncertainty reading — reporting high
uncertainty for work the drive layer has deliberately suspended. (Metacog is off by default, so
low-impact today.)

### BUG — LOW — gain-budget SKIP path blends a yield without a basis-change guard
`_SKIP_SQL` ([gain_budget.py:218-232](../../src/nmem_sym/gain_budget.py#L218)) folds a supplied
measurement into `gain_ewma` unconditionally, with no `yield_basis IS DISTINCT FROM` replace-vs-blend
guard and never stamps `yield_basis` (unlike `_RAN_SQL` [gain_budget.py:145](../../src/nmem_sym/gain_budget.py#L145)).
On SKIP with a new-basis harvest, units mix — the exact "old value dominates for ~1/alpha runs"
failure the module was rewritten to prevent. Narrow window, so LOW.

### DEAD CODE — LOW — tested-but-unused utilities
- `drive_backoff.is_suspended()` ([drive_backoff.py:119](../../src/nmem_sym/drive_backoff.py#L119)) —
  only tests call it; production uses the `load_suspensions` projection (deliberate, per the
  "accumulator must not query the async ledger" note).
- `self._competence_backoff_suspended` (bridge, init [bridge.py:316](../../src/nmem_sym/bridge.py#L316),
  written 1694/5123) — no production read; actual gating is via `c.suspended_until`. Vestigial
  (contrast `_recall_backoff_suspended`, which *is* read at the pump gate).
