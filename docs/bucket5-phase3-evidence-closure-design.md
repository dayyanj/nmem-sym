# Bucket 5 — Phase 3: evidence-gated closure — design

Status: **STAGE A BUILT (2026-10-03, flag OFF / default, byte-identical).** `nmem_sym/goal_close_gate.py`
(pure `evaluate_close_gate` + `_resolve_latest` + fire-and-forget `schedule`/`_bounded_record`/
`record_close_gate_shadow` + `gate_stats` + `counters`) + the gated measure-only seam in
`goals.resolve_goal` + migration 074 + schema.sql mirror + config `goal_close_gate_shadow`. Tests
`tests/test_goal_close_gate.py` (pure decision + strict-never-raises + conflict + seam byte-identical +
fire-and-forget + DB recorder: latest-run selection, owner match, as-of bound, conflict, unowned,
coverage, cross-tab) — **33 green; full regression 1212 green.** Stage-A Codex `gpt-6-astra` code-review
folded (11 findings): strict-typed never-raises + `is_leaf is True` (#11); equal-timestamp conflict →
unknown via `_resolve_latest` (#7); missing-owner → no cross-owner read → allow (#6); persist the
effective evidence owner (#10); as-of bound captured at the seam (#3); cancellation/missing-goal counters
+ exactly-one-terminal-bucket accounting (#9); `latest_run_at` recorded for the staleness audit (#5).
Accepted-as-residual (consistent with the Phase-1b/2 sibling observers, measure-only blocks nothing):
shared-pool bound not a dedicated observer pool (#1), one-time `ensure_schema` DDL since migrations
provision in production (#2/#8), metadata read in the detached task a hair post-close (#4). A second Codex
CONFIRMATION pass folded 4 more hardenings: exact built-in `type()` guards (a broken str-subclass would
raise on set membership); conservative tie-handling — absence redirects ONLY when EVERY latest-timestamp
run agrees it is absent (an absent class tied with any inconclusive class → unknown/allow, via
`_resolve_latest`); cancellation booked once in the task done-callback (`_on_done`) so a cancel-before-start
is still counted; `no_goal` counted after the acquire block exits (no double-count with a release
timeout). **35 tests green.** **NOT yet armed on Michelle** (next live step → Stage B audit → Stage C
enforce). Design
(reconciled Claude + Codex, below) unchanged.

Original status: **DESIGN — reconciled Claude + Codex `gpt-6-astra` (2026-10-03).** Third increment of Bucket 5
and the FIRST behaviour-changing (non-shadow) step. Phases 1/1b/2 only *measured*; Phase 3 prevents a
measured-unsupported close from writing `achieved`. Composes Bucket 2's `outcome_evidence` (deliverable
axis) with Bucket 5's closure chokepoint. **Codex design-critique folded (15 findings) — it forced a
major narrowing: the enforceable slice is now one gate on one task-type with one fully-specified
landing; the multi-state landing lifecycle, the parent sweep, and the authority bypass are demoted to
diagnostic/deferred.** Disposition table at the end. Entry inputs:
`bucket5-phase2-completion-contracts-design.md`, `bucket5-goal-lifecycle-design.md` (master §3/§6,
`ClosureCertificate`), `[[bucket5-stranded-parents]]`, the spine (`spine_pg.PgAtomicApply` — the
single-txn guarded-write primitive this reuses).

---

## The measured diagnosis this fixes
Shadow measurement has **converged** (Michelle, flags armed):
- **97–98% of closes are DIRECT leaf resolutions**, rollup ~2%. The dysfunction lives at the direct
  leaf close.
- Of assessed achieved **`lookup` leaves: ~70% are "announcements"** — "Identify the Spwig repo URL",
  `achieved` with **no deliverable**. The Bucket-2 T006 "announcement became the product" at the
  Bucket-5 closure point.
- Failed lookups → `unknown` (reach, not requirement failure). ~33% `uncontracted`, 27% `inquiry`
  deferred, `negative_search` = 0 live. **14 stranded parents** (`[[bucket5-stranded-parents]]`).

**The only population we can act on with confidence:** achieved `lookup` leaves that carry *positive,
authoritative, recent* evidence of a missing deliverable. That single gate is the entire behaviour
change this phase ships. The other pieces exist only to keep it honest and reversible.

---

## The structural seam: decide BEFORE the commit (and return a typed result)
Today `resolve_goal` (goals.py:873) runs the atomic guarded terminal `UPDATE`, then — only after
`if resolved is None: return` (line 900) — fires the fire-and-forget shadows. **The shadows observe a
close that already committed; enforcement cannot live there.** Phase 3 adds a pre-close gate computed
*before* the UPDATE, and — Codex #7 — resolve_goal gains a **typed result** so callers never read a
redirect as success:

```
ResolutionResult ∈ { ACHIEVED, REDIRECTED(landing), NOT_MATCHED }

resolve_goal(goal_id, status=achieved, …) -> ResolutionResult:
    if CLOSE_GATE on and status == achieved:
        decision = evaluate_close_gate(snapshot)     # pure fn over a captured snapshot; §Gate
        if decision.redirect:
            return apply_redirect(...)               # ONE spine txn; §Landing → REDIRECTED
    resolved = UPDATE … SET status=achieved …        # unchanged; flag-off byte-identical → ACHIEVED/NOT_MATCHED
```
Flag `NMEM_SYM_GOAL_CLOSE_GATE` (default OFF). OFF → gate never called, UPDATE byte-identical, result is
ACHIEVED/NOT_MATCHED exactly as callers see today (the enum is additive; the current `-> None` return
maps to NOT_MATCHED on no-match and ACHIEVED on match). **Before arming, audit every `resolve_goal`
caller** (pursuit success, G2b plan completion, remedy notify-after-terminalize, the bridge
abandon/give-up site) to confirm none runs success-specific effects — announce completion, release work,
advance/credit a parent, reward procedures — on a REDIRECTED result. That caller audit is a build
prerequisite, not an afterthought.

### Race is benign-by-direction (Codex #4)
The pre-close read and the UPDATE are not one atomic read-decide-write over the evidence premises.
Between them evidence can arrive or the objective can change. This is acceptable **only because the gate
is one-directional**: a stale decision can at worst (a) redirect a close we would now allow → a *deferral*
of a true close, recoverable on the next attempt, or (b) allow a close we would now block → we simply
miss one — the pre-gate status quo. Neither corrupts state. We still snapshot the decision inputs +
their revisions on the record, and re-read nothing speculatively. We do NOT claim decision-time
atomicity we can't provide.

---

## Piece 1 — the gate (narrowed to where absence is unambiguous)
`evaluate_close_gate(snapshot) -> CloseDecision{action: allow | redirect, verdict, evidence_refs,
reason}`. A **pure decision function** over a snapshot; the DB reads that build the snapshot are a
**separate, deadline-bounded** step (Codex #15) — not inside the pure core. Redirect fires only when ALL
hold:

1. **`contract_status == contracted`** AND **`task_type == lookup`** (Codex #3: `uncontracted`/
   `needs_spec` are contract-statuses not task-types — the real predicate is the pair). `artifact` is
   **dropped from this slice** — no confident digest/coverage verifier yet; it stays `allow`.
   `negative_search` stays `allow` (0 live + the scope-naivety residual from Phase 2 — never block on an
   unvalidated inversion). `inquiry` / everything non-`lookup` → `allow`.
2. **Leaf** = *no children in the goal graph*, validated at transition time (Codex #11), not
   `parent_id IS NULL`. Note the **decomposition escape** explicitly: an unsupported leaf that later
   sprouts a child leaves the gate scope — acceptable for slice 1 (it stops being an announcement-leaf),
   recorded as a known boundary.
3. **Authoritative, recent, bound evidence** (Codex #1, #2): a **RUN-level** (`subject_kind='run'`)
   outcome for *this* goal_id, owner-scope-matched, that is the **latest terminal run** for the
   resolution episode. CALL-level `empty_result` (an intermediate search) and missing metadata are
   **NOT** positive absence → `unknown`. The block trigger is a latest-terminal-RUN `empty_result` /
   `success_no_deliverable`. Anything older, call-level, call-vs-run-conflicting, or absent → `unknown`.
4. Verdict mapping: `satisfied` (run `success_with_deliverable`) → **allow**; authoritative-run
   `unsatisfied` (per #3) → **redirect**; `unknown` (no bound run / conflict / stale / coverage-partial)
   → **allow**.

**The rule, honestly stated:** *block ONLY when a goal-bound, owner-matched, latest-terminal RUN shows
the deliverable is absent; allow whenever we are unsure.* `outcome_evidence` coverage is partial and
recent (only under `NMEM_SYM_OUTCOME_AXIS`), so the gate correctly fires rarely until that axis matures
— a conservative, not a broken, state (and Stage A measures exactly how often).

**Bounded retrieval + outage visibility (Codex #15):** the evidence read has a deadline; timeout /
cancel / malformed → `unknown` → allow, and increments a **distinct counter** per cause
(missing / conflict / stale / malformed / verifier_error / timeout). Sustained fallback (the gate
silently degrading to always-allow because reads keep failing) must be VISIBLE in the counters during
rollout, not hidden behind "never raises".

---

## Piece 2 — ONE landing, fully specified, with a durable consumer
Codex #6/#8/#12 are decisive: a multi-state `waiting_evidence → cooldown → needs_spec → surfaced`
machine with a monotonic counter is a lifecycle project with unspecified consumers and concurrency —
too much to arm safely in slice 1. **Collapse to a single landing**: a redirected close does not write
`achieved`; it **surfaces the goal to the requester/authority review queue** and leaves the goal in its
current non-terminal status (no novel status/plan_state combo invented — Codex #6). The redirect is ONE
atomic transaction via `spine_pg.PgAtomicApply`, idempotent by the resolution attempt event_id
(Codex #5):

```
apply_redirect = AtomicApply(one txn):
  guarded no-op/keep-active on symbol_goals (SAME owner+require_status WHERE; 0 rows → write NOTHING, return NOT_MATCHED)
  + INSERT goal_close_block(goal_id, owner_scope, resolution_event_id UNIQUE, task_type, verdict,
        evidence_revision, reason='evidence_gap', landing='surfaced', created_at)   -- observational+operational, idempotent
  + stage an outbox 'goal.close_blocked' wake                                        -- the DURABLE consumer
```
- **The consumer is durable, not a cooldown timer** (Codex #8): the outbox record + a guaranteed
  periodic scanner over `goal_close_block WHERE landing='surfaced' AND unresolved` is the wake. Restart
  recovery = the scanner re-reads the table; nothing lives only in memory. This satisfies master §6
  "every nonterminal state has a guaranteed consumer or recorded wake" — the block row IS the recorded
  wake, and a named consumer (the review/surface queue) owns it.
- **No retry counter, no cooldown, no escalation in slice 1.** A surfaced goal waits for authority/
  requester disposition or new evidence; it is not auto-re-pursued into a block loop (which is the thrash
  we feared) because surfacing removes it from the autonomous close path until a human/authority or fresh
  authoritative evidence acts. The `waiting_evidence`/cooldown/bounded-retry multi-state machine +
  atomic counter is **explicitly deferred to Phase 3b** once we've watched the surfaced volume.
- **Not an auth/capability wall** (T132 lane): `reason='evidence_gap'`, structurally distinct from a
  Bucket-2 `constraint_blocked` lease. MUST NOT feed `giveup.py`/`remedy.py` or mint a boundary. A
  missing deliverable is a *completion* gap, never a *capability* gap.

---

## Piece 3 — stranded-parent sweep: DIAGNOSTIC ONLY this phase (Codex #10)
Codex is right that Piece 1's `allow`-for-non-leaf is *permission not to intervene*, NOT proof of parent
completion, and that honest parent closure needs a parent verifier + a route-eligibility model +
(deferred) durable requirement identities. So this phase does **not** promise to drain the 14 parents.
The sweep is **diagnostic**: enumerate open parents with all children terminal
(`goal_completion_shadow.stranded_parents`), **net out standing/PROTECT/obligation/quest-root**
(`[[bucket5-stranded-parents]]` caveat), and for each record (to an observational table) what a future
parent verifier *would need* — which requirements map to which child evidence, whether a
`ClosureCertificate` is constructible. **No transitions.** Real parent closure (with a parent verifier,
route-eligibility, and the certificate) is Phase 3b/Phase 4. This keeps us from resurrecting the
rollup-as-authority under a new name while we still lack the parent verifier.

---

## Safe rollout (reversible, staged; observational ≠ operational — Codex #13, #14)
1. **Stage A — shadow-enforce AT THE SEAM (not the post-commit observer).** Compute
   `evaluate_close_gate` synchronously at the pre-close seam with the gate flag in a *measure-only*
   mode, writing `would_block`/`would_land` + the full decision snapshot to a **separate observational
   table** (`goal_close_gate_shadow`), distinct from the operational `goal_close_block`. The close still
   proceeds. Codex #13: the existing post-commit Phase-2 shadow is async, droppable, and sees
   post-close evidence/topology — it can NOT establish the real pre-close population. Measuring at the
   seam does. Record drops/counters separately; audit BOTH would-block rows AND boundary would-allow
   rows.
2. **Stage B — audit the would-block set.** Manually adjudicate a stratified sample (incl. agreements)
   from `goal_close_gate_shadow`. Confirm we block announcements, not real completions we failed to
   measure. Publish counts + coverage with an honest denominator.
3. **Stage C — arm `NMEM_SYM_GOAL_CLOSE_GATE`** on Michelle. Redirect now happens via the one atomic
   landing. Separate flag `NMEM_SYM_STRANDED_SWEEP` for the diagnostic sweep (no transitions either way
   this phase).

**Flag-combo + reversibility policy (Codex #14), stated explicitly:**
- `goal_close_gate_shadow` is OBSERVATIONAL — writing it never affects admission/scheduling.
- `goal_close_block` is OPERATIONAL (surfacing removes from the autonomous close path). Flipping the
  gate flag OFF disables *future* redirects (byte-identical going forward) but does NOT auto-reverse
  goals already surfaced — **disabling enforcement ≠ reversing prior transitions.** A documented recovery
  op re-admits surfaced goals if we abandon the feature. Slice 1 writes `goal_close_block` only when the
  gate is ARMED (Stage C), never in Stage A — so dry-run can never perturb scheduling before enforcement.

---

## Invariants / acceptance
- **Flag OFF → byte-identical.** Gate not called; UPDATE unchanged; no reads, no companion writes;
  result enum maps to today's behaviour.
- **Block only on authoritative positive absence.** Latest-terminal RUN `empty_result`/
  `success_no_deliverable`, goal-bound + owner-matched, `contracted` + `lookup` + leaf. `unknown`/
  stale/call-level/conflict/missing NEVER blocks.
- **Neutral everywhere else.** artifact / inquiry / negative_search / uncontracted / needs_spec /
  non-leaf / non-achieved / failed / abandoned → always allow.
- **Typed result + caller audit.** No caller runs success effects on REDIRECTED; audit is a build gate.
- **Atomic redirect.** Transition-keep + block row + durable wake in ONE spine txn, idempotent by
  resolution event_id; 0-row guard → write nothing.
- **Durable consumer.** Every surfaced goal has an outbox wake + a scanner-owned review-queue entry
  (restart-recoverable); zero nonterminal goals without a consumer.
- **Not a wall.** `evidence_gap` never feeds give-up / mints a boundary.
- **Outage-visible.** Pure decision + deadline-bounded retrieval; per-cause counters; sustained
  always-allow fallback is visible, not silent.
- **Sweep is diagnostic-only**, nets out standing/protected, writes no transitions.
- **Observational ≠ operational**; disabling ≠ reversing (documented recovery op).

## Out of scope (Phase 3b / 4+)
The multi-state landing lifecycle (`waiting_evidence`/cooldown/bounded-retry/needs_spec escalation) + its
atomic counter + progress definition + new-evidence-invalidation; the **authority/requester acceptance
bypass** (Codex #9 — needs authenticated trusted provenance + authority/scope/contract-revision/
contract-permits-acceptance checks; deferred rather than shipped half-enforced); `artifact` verification
(digest/coverage); the **parent verifier + route-eligibility model** that would let the stranded sweep
actually close parents; durable requirement identities + the prospective pre-execution cohort;
`bind_procedure`/verified plan execution; lease-driven route suspension; duplicate drain; formal rollup
retirement. Phase 3 ships ONE gate (contracted lookup leaf, authoritative-absence) + ONE surfaced landing
+ a diagnostic sweep. Nothing more.

---

## Codex critique → disposition (15 findings)
| # | Sev | Finding | Disposition |
|---|---|---|---|
| 1 | P1 | `empty_result`/`no_deliverable` ≠ complete-outcome absence (intermediate search) | **Folded** — require latest-terminal **RUN**-level evidence; call-level/missing → unknown |
| 2 | P1 | Evidence bound to goal_id, not to the work being closed | **Folded** — admissibility = owner-match + latest-terminal-run for the resolution episode; stale/conflict → unknown |
| 3 | P1 | Regex classifier promoted to verifier; `uncontracted`/`needs_spec` are contract-status not task-type | **Folded** — gate predicate = `contract_status==contracted` AND `task_type==lookup`; narrowed |
| 4 | P1 | Pre-read then UPDATE not atomic over decision premises | **Folded (bounded)** — documented benign-by-direction (redirect only defers/misses, never corrupts) + snapshot inputs; no false atomicity claim |
| 5 | P1 | Landing+block+consumer lack atomicity | **Folded** — ONE `spine_pg.PgAtomicApply` txn, idempotent by resolution event_id |
| 6 | P1 | Landing vocabulary not a real executable lifecycle transition | **Folded by narrowing** — no novel status invented; collapse to a single `surfaced` landing; keep current status |
| 7 | P1 | Caller contract for a blocked resolution missing | **Folded** — typed `ResolutionResult{ACHIEVED/REDIRECTED/NOT_MATCHED}` + mandatory caller audit before arming |
| 8 | P1 | Cooldown ≠ guaranteed consumer | **Folded** — durable outbox wake + scanner-owned review queue + restart recovery (not a timer) |
| 9 | P1 | Authority bypass is an unenforced auth boundary | **Deferred out of slice 1** — needs authenticated provenance + authority/scope/contract-revision checks; not shipped half-done |
| 10 | P1 | Sweep needs a parent verifier Piece 1 doesn't give; `allow`≠`satisfied` | **Folded** — sweep demoted to DIAGNOSTIC-only; no parent transitions; real closure deferred |
| 11 | P1 | Leaf predicate can exempt wrong goals; decomposition escape | **Folded** — leaf = no children in graph, validated at transition time; decomposition-escape documented |
| 12 | P2 | Escalation counter incoherent under concurrency/duplicates | **Folded by deferral** — no counter in slice 1 (single surfaced landing); the counter machine moves to 3b with atomic counting specified |
| 13 | P2 | Post-commit observer ≠ exact pre-close population | **Folded** — Stage A measures synchronously at the seam into a separate observational table |
| 14 | P2 | Flag-off equivalence ignores persistent landing state | **Folded** — observational≠operational; flag-off disables future redirects but documented recovery op reverses prior; Stage A writes no operational rows |
| 15 | P2 | "Never raises" omits latency/outage visibility | **Folded** — pure decision + deadline-bounded retrieval + per-cause counters + visible sustained fallback |

## Open questions (carried to build)
- Exact "latest terminal run for the resolution episode" query given `outcome_evidence` has no episode
  column — bind by `goal_id` + `subject_kind='run'` + max `created_at` ≤ resolve time? Validate against
  Michelle's rows in Stage A.
- How often an achieved lookup leaf actually HAS a bound terminal run vs none (→ gate fires rarely until
  the outcome axis matures) — Stage A quantifies; acceptable-but-state-it.
- The review-queue consumer: reuse an existing surface/notification path or a new scanner tick? (ties to
  the dormant `spine_outbox_worker` — register a `goal.close_blocked` handler.)

## Stage C — SHIPPED 2026-10-08 (enforce, behind `NMEM_SYM_GOAL_CLOSE_GATE_ENFORCE`, default-off)

Stage B validated the gate on live data (Michelle): the over-block fix holds — under the v3 classifier the
gate blocks **0** closes on `success_no_deliverable` (was 139 under v2), and the rare `empty_result`
lookup-leaf case is the only remaining block trigger, with no false-allows inside the gated class. Stage C
arms that validated gate.

**Redirect semantics (decided — the lowest-churn option).** When the gate fires (contracted · lookup ·
leaf · achieved · latest terminal run authoritatively empty), the close is written as **`abandoned`** (not
the asserted `achieved`) with reason `close_gate:empty_result`, rather than the elaborate "`surfaced`
landing + review-queue consumer" Piece-2 originally sketched. Rationale: an authoritative-empty lookup did
not achieve its deliverable, so (a) it must not teach a false success — the `abandoned` path records a
failed A2 trial, gives no competence credit, emits `goal.abandoned`; (b) it must not churn — `abandoned` is
terminal AND, unlike `failed`, does **not** trip remedy's wrong-strategy re-plan, so no sibling re-mint; (c)
it needs no new nonterminal state or consumer (avoids the "every nonterminal state needs a consumer"
hazard). This is strictly simpler than the surfaced-landing design and carries less risk for a first live
enforcement; the richer landing/authority model remains available for 3b if a reversible, requester-visible
redirect is later wanted.

**Mechanism.** `resolve_goal` calls `goal_close_gate.decide_close_gate()` **synchronously, BEFORE** the
status UPDATE (so a redirect can substitute the written status). It is **bounded + fail-open**: any read
error / timeout / absent-goal returns `None` → the asserted `achieved` is left untouched (a verifier hiccup
never changes a close). One audited row (`enforced=true`, migration 075 adds the column) is written
**POST-commit**, and only when the UPDATE actually matched — so a no-match close (already-terminal / owner
mismatch) records nothing. When enforcement makes a decision it **supersedes** the Stage-A fire-and-forget
observer for that close (no double/contradictory row), keeping exactly one row per close and continuous
measurement. `decide_close_gate` and the shadow observer share one `_read_and_decide` helper so they can
never drift. Requires the `NMEM_SYM_OUTCOME_AXIS` producer for evidence. Tests: 8 added (5 seam + 3
end-to-end through `resolve_goal` on real Postgres); full suite green (only pre-existing `nmem_act`-import /
reflection-WIP failures remain, proven independent of this change).

**DELIBERATE SCOPE LIMIT (the honest residual).** Stage C enforces ONLY the unambiguous `empty_result`
block — it does **NOT** widen to the mass of the leak (`success_no_deliverable` / `insufficient_for_achieved`,
~590 direct + ~255 parent-rollup closes on Michelle). `swd` is genuinely ambiguous at the outcome-class
level — a lookup's answer can *be* the deliverable as text, with no file artifact, which is indistinguishable
from an announcement-not-receipt without reading the run's CONTENT. Blocking `swd` was exactly the Stage-A
over-block that Stage B fixed. Closing that larger leak needs run-CONTENT discrimination (e.g. the structured
`pursue_knowledge` `{sought, found, gaps}` result — if `found` is empty it's announcement-not-receipt; if
populated it's a legitimate text-answer close). That is a **separate future slice**, gated on the structured
result signal maturing fleet-wide — NOT part of Stage C. Stage C's value is completing the enforcement
mechanism on the signal we can trust; the swd slice is tracked, not silently punted.

**Arming plan.** Default-off. Arm on Michelle first (she has the producer + the richest evidence), watch the
`enforced=true` rows + `enforce_counters()` (redirected / allowed / errors / timeouts) for a day, confirm the
redirects are genuine authoritative-empty lookups (not misclassified), then fleet. The stranded-parents
sub-thread is already closed (self-drained 15→2).
