
### 18.11 Multi-axis curiosity mirroring — landed DEFAULT-OFF; lifecycle deferred (2026-09-11)

To surface the uncertainty michelle's curiosity signals already carry (§18.9/§18.10 root cause:
winner-take-all on `trigger_type` mirrors every signal to novelty and DISCARDS the ~0.3
uncertainty_score), `bridge._sync_curiosity_concerns` gained a `curiosity_multiaxis_mirror`
mode: mirror a concern to EACH scored axis-drive (novelty/uncertainty/coherence), pressure ∝
that axis's own score, keyed per `(signal, axis)`, floored by `curiosity_axis_min_score`.

**codex found the one-signal→N-actionable-concerns design needs sibling-coordination through the
WHOLE concern lifecycle** (3 rounds): dispatch guard (fixed — `ConcernStore.mark_acting/
clear_acting` now cover siblings sharing `curiosity_signal_id`), **plus** two deferred:
- **P2-a (resolution):** on successful signal completion only the SELECTED concern resolves;
  siblings keep pressure and can re-dispatch the resolved signal. Success should resolve ALL
  the signal's axis concerns; failure should only release guards.
- **P2-b (recreation):** an axis concern recreated (after decay/cap eviction) while a sibling
  has outstanding work is initialised UNGUARDED → eligible for duplicate work.

**Decision (founder): land DEFAULT-OFF and test the lever's VALUE before investing in the
lifecycle machinery.** Rationale: at michelle's ambient uncertainty (~0.3 ≪ the 0.9 firing
threshold) the sub-dominant axes never fire, so none of these bugs manifest — the feature is
safe to enable for TESTING whether the surfaced uncertainty is (a) read by the controller (fix
A) and (b) query-responsive (§18.10). Only if it proves valuable do we build the correct
default-on.

**Correct default-on path (when/if the lever proves its worth): the PRESSURE-ONLY redesign** —
keep exactly ONE actionable concern per signal (dominant axis; lifecycle 100% unchanged) and
make sub-dominant axes NON-ACTIONABLE pressure-bearing concerns (a `Concern.actionable` flag +
`top()`/dispatch skip). That gives the controller a readable uncertainty pressure with ZERO
dispatch → the entire duplicate-action bug class (P2-a/P2-b and the dispatch guard) disappears,
and default-on stays correct. Preferred over threading sibling-coordination through the
drive-relief lifecycle. Deferred until the value test passes.
