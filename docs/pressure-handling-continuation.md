# Pressure-handling redesign — continuation runbook

Handoff for resuming the drive/affective work (Loops −1, 2a, 2c, 2d) with the same rigor.
Design lives in `pressure-handling-design.md` (§1–11). This file is the operational HOW + state.

## Shipped so far (all on nmem-sym `main`, live on michelle)
- **Loop −1** `35d61b6` — honest discharge: a non-matching handler's `None` must ABSTAIN, not force full relief.
- **Loop 2a** `6c92139`→`451631c` (13 commits, **12 codex rounds**) — A6 relief engine: coherence routes to
  `reconcile` (evidence-gated belief revision), NOT `dreamstate`. Two-stage relief + in-flight guard. Killed the
  path_bridge churn (validated live: 0 generated since deploy, was ~60/hr).
- **Loop 2c** `f9c0ef4`→`1fd5f40` (**10 codex rounds**, 17 findings) — A7 affective integrity: conscience-gated
  self-deception → durable **guilt** drive (concerns) → FESTERS to threshold → `reckon` → exact **clawback** +
  pride/shame journal → narrative_self. Validated live end-to-end (self-deceive→fester→reckon→pride).
- **Loop 2d** `9086f89`,`4f409e8`,`7aadacd`,`3290b6e` (**3 codex rounds**) — A7b emotion coupling: carried guilt
  drags valence + dominance down (felt); chronic → `shame` region; shame/guilt emotion raises effective conscience
  in `_should_self_deceive` (self-correcting brake). Validated live (guilt drove valence −0.51, dominance 0.001).
- **Loop 2e** `dd6c981`→`ff5b262` (**4 codex rounds, 6 P2**) — OMISSION guilt (willful blindness vs naivety,
  design §12): a dissonance signal is conscience-gated DAMPED at perception (`DriveAccumulator.on_event`) →
  attenuated concern + a durable-but-evictable `_damped` stamp (inert drive, slow-decay TTL = the naivety
  window). Same signal recurring while stamped → matures into a plain A7 `papered_over` guilt concern (reckoned
  identically). Flag `NMEM_SYM_DRIVES_OMISSION_GUILT=1`.
- **§15 integrity correction** `535c216` (**codex clean**) — a codex critique of the (design-only) Loop 2g
  surfaced two pre-existing defects in the SHIPPED loops, now fixed + live: reckoning credit is outcome-scoped
  (resolved→capability+pride, accepted→throttled pride only, moot→neither) so guilt can't be farmed for
  self-model credit (D1); the clawback restores `max(current, residual)` so it never relieves legitimate
  intervening pressure (D2); a ferment-liveness guard fails fast if guilt can't rise above its firing threshold.
  The "strictly worse than honest-once" claim is reframed to a narrower provable invariant (design §15.1).
  Deferred: fair debt-servicing under arbiter contention; the versioned repayment ledger (load-bearing at 2g).
- **Loop 2f** `c1b288b`→`e2ba672` (**2 codex rounds, 2 P2**) — BELIEF-FALL maturation (design §13), completes
  omission guilt + unlocks damping `hypothesis.disputed` (both signals now dampable). A read-only periodic
  AUDIT (`bridge._audit_damped_stamps`, debounced in tick_drives BEFORE the shame drain) matures a damped stamp
  when its target belief FALLS (hypothesis superseded/archived/gone → guilt; grounded → vindicated/retired;
  edge ltd_score≥0.7/weight-floored/gone → guilt), `face_now=False` (residual 0 — belief already gone). Window
  widened 28min→~24h (one TTL for recurrence + belief-fall). codex fixes: stamp-identity revalidation after the
  async fetch; settle lazy decay before auditing (event mode). Integration-proven against michelle's real graph.

**michelle env flags (`~/michelle/michelle.env`, live):** `NMEM_SYM_DRIVES_ENABLED`, `RELIEF_ENGINE=1`,
`HONEST_DISCHARGE=1`, `CONCERNS_ENABLED`, `CONCERN_PERSISTENCE_ENABLED=1`, `AFFECTIVE_INTEGRITY=1`,
`CONSCIENCE=0.5` (testbed observability), `EMOTION_ENABLED`, `OMISSION_GUILT=1` (Loop 2e). Config
validators coerce the deps.

## ⚠ Concurrent work on nmem-sym
Another session (DJ-AI, "metacognitive control", causal self-model Levels 4-7 — see the
`nmem-metacognitive-control-design` memory) commits to the SAME `main` interleaved with these loops
(`feat(metacog)…`, `docs(metacog)…`). **HEAD may not be your last commit.** Before landing:
`git log --oneline` to see the real HEAD, pick codex `--base` = the commit just before YOUR loop's first
commit, and never `git reset`/rebase over their commits. michelle's editable install runs whatever's on the
filesystem, so both workstreams' code is live together (compatible so far, 0 boot errors).

## The rigor loop (per behavioural change, before landing)
1. Edit on the NAS repo `/mnt/nas_projects/apps/nmem-sym`. Commit (co-author trailer `Claude Opus 4.8 (1M context)`).
2. **codex adversarial review** in a clean worktree (per `run-codex-before-landing` memory):
   ```
   cd <scratchpad>/nmemsym-codex && git fetch -q /mnt/nas_projects/apps/nmem-sym; git checkout -q <new-sha>
   codex exec review --base <pre-loop-sha>     # run in BACKGROUND (~3 min); read the output file
   ```
   Fix every finding (they are almost all real), re-commit, re-review. Converge to
   **"No actionable regressions were identified."** codex's env lacks `sentence_transformers` so it can't run
   pytest — it reasons about the diff; the 3 `test_recall_drive` failures it may cite are PRE-EXISTING (fail on base).
3. **Tests** run on dj-ai-03 (nmem_sym isn't in the NAS `.venv`):
   `ssh dj-ai-03 'cd /mnt/nas_projects/apps/nmem-sym && ~/michelle/venv/bin/python -m pytest -q'`
   Baseline: **3 pre-existing `test_recall_drive` failures** — ignore them; everything else must be green.
4. **Deploy** = `ssh dj-ai-03 'systemctl --user restart michelle-ai'` (editable install picks up the NAS source).
   Health: `curl -s http://localhost:9350/health`. Check `journalctl --user -u michelle-ai` for boot errors.

## DB access (michelle is on dj-ai-03; DB only reachable there)
```
ssh dj-ai-03 'set -a; . ~/michelle/michelle.env 2>/dev/null; set +a;
  DSN="$(printf "%s" "$MICHELLE_DB_DSN_ASYNC" | sed -E "s#postgresql\+asyncpg#postgresql#; s#\?.*##")";
  PW="$(printf "%s" "$MICHELLE_DB_DSN_ASYNC" | sed -E "s#.*://[^:]+:([^@]+)@.*#\1#")";
  PGPASSWORD="$PW" psql "$DSN" -f /tmp/x.sql'
```
**Gotcha:** inline `%`/quotes over ssh break repeatedly — always write SQL to a local file, `scp` to
`dj-ai-03:/tmp`, and `psql -f`. Key tables: `symbol_concerns` (drive/target_kind/target_ref/pressure/
activation_hint; concern_key = `{drive}:{target_kind}:{k=v,…sorted}`), `symbol_hypotheses`, `emotional_states`
(valence/arousal/dominance/category), `drive_history`, `nmem_journal_entries` (agent_id=`michelle`; affect tags).

## Forcing a live demo (michelle goes quiescent — coherence net-decays when idle)
Coherence fires only on cognitive-dissonance events; idle michelle won't trigger the loops. To force:
**stop michelle** (so its concern flush can't prune) → INSERT concerns into `symbol_concerns` (last_reinforced =
`extract(epoch from now())`) → **start**. Seeds load on boot.
- Self-deception demo: `coherence:hypothesis:hypothesis_id=<id>` concerns at pressure ~1.0 on real speculative
  hyps that still have a LIVE speculative competitor; drop `CONSCIENCE` (e.g. 0.1) + raise
  `SELF_DECEPTION_TEMPTATION_GAIN` for near-certain self-deception.
- Felt-state demo: `guilt:papered_over` concerns (`target_ref` `{"_orig_kind":"hypothesis","hypothesis_id":<id>}`,
  `activation_hint` = the stored residual). Chronic pile → valence/dominance crash.
- **Always clean up**: `DELETE FROM symbol_concerns` (michelle stopped) + restore `CONSCIENCE=0.5`.

## Next loops (deferred)
- ~~**Omission-guilt (willful blindness vs naivety)**~~ — SHIPPED: Loop 2e (recurrence, design §12) + Loop 2f
  (belief-fall via read-only audit, design §13). Both `extraction.contradiction` and `hypothesis.disputed` are
  dampable; maturation = recurrence OR belief-fall within the ~24h window.
- **Wider self-deceptive repertoire** — external attribution / compartmentalisation / confabulated narrative beyond
  the one `rationalize` action; each stamped with its own guilt character; selector chooses among dishonest
  strategies (LLM-for-ambiguous territory).
- Smaller: outward-async generation token (§9); diffuse edge-contradiction fallback (§9, concerns-disabled only).
