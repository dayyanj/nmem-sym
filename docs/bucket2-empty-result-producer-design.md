# Bucket 2 — producer: emit `empty_result` for a genuine searched-nothing — design

Status: **DESIGN — reconciled Claude + Codex `gpt-6-astra` (2026-10-04).** Codex design-critique folded
(7 findings) — it narrowed the slice to **CALL-level only** and sharpened the trust boundary. Reconciliation
summary + disposition table at the end; the original design (with the superseded run-level part) follows
below it for the record.

## BUILT (2026-10-04, flag-gated / axis-off byte-identical)
`nmem-act/src/nmem_act/outcome_bridge.py` (SUCCESS branch reads `result_empty`, passes BOTH axes →
`EMPTY_RESULT` / `INDETERMINATE`-on-conflict) + `nmem/src/nmem/agent_core/project_tools.py`
(`project_grep` + `project_find_files` declare `result_empty` ONLY on a clean, COMPLETE-coverage,
zero-result success, axis-gated). No run-level change. Tests: `nmem-act/tests/test_outcome_bridge.py`
(declared-empty→EMPTY_RESULT, strict `is True`, empty+verifier→INDETERMINATE conflict, error-wins) +
`nmem/tests/test_agent_core_project_tools.py` (clean-empty declares; matches/flag-off/no-scope/partial-
roots do NOT). **nmem-act 119 green; nmem project_tools 22 green.** Two Codex code-review passes folded:
(review) walker-timeout fold, swallowed FS-error tracking (read_errors + os.walk onerror), missing-root
no_scope, axis-gated stamp (chat_tools forwards obs to the model → gating keeps flag-off byte-identical);
(confirmation) **fixed a real regression** — a grep regex-deadline early-return still had the old 5-tuple
shape vs the new 6-tuple caller → `ValueError`/execution_fault (now 6-tuple); `os.path.isfile` swallows
`OSError` so a stat failure faked absence → switched to `os.stat`+`S_ISREG` marking `walk_error`;
partially-unavailable roots (`_roots()` silently drops a missing root) now set `scope_incomplete` →
suppress empty. NOT yet deployed to Michelle at authoring; deploy = code change + `docker restart`
(`NMEM_SYM_OUTCOME_AXIS` already on).

## RECONCILED SLICE (what actually gets built)
**Call-level `empty_result` only — no run-level aggregation.** Codex #1 is decisive: "every child call
returned empty" does NOT prove the *run* completed (the agent may have searched the wrong scope / omitted
a required search / stopped without a verdict), so synthesizing a run-level `COMPLETED_EMPTY` would
fabricate a completion claim. **Drop part C entirely.** `run_finalize`/`resolve_run_terminal` are
untouched. Prereq-1 produces the honest-negative FACT at the call level; interpreting it is the gate's job.

**Three concrete changes:**
1. **Host tools own the empty declaration, using coverage facts they ALREADY compute.** `project_grep`
   already returns `observations={"matches":[...], "incomplete":bool, "truncated":bool, ...}` where
   `incomplete = timed_out or skipped_large>0 or scan_truncated`; `project_find_files` returns
   `{"files":[...], "incomplete":bool, "truncated":bool}`. A TRUSTWORTHY empty is therefore
   `success AND result-collection present-and-empty AND not incomplete AND not truncated` — the tool
   stamps `observations["result_empty"] = True` ONLY then. This answers Codex #5 (coverage/authority is
   judged where the coverage facts live — the tool — not from a bare count): an incomplete/truncated/
   timed-out/skipped scan NEVER declares empty. Slice-1 tools: `project_grep`, `project_find_files` (the
   dominant would-block population). `repo_list_dir` (empty-dir ≠ target-absent) and `code_symbols`
   (index staleness) are deferred — murkier eligibility.
2. **Bridge reads the generic declared fact + passes BOTH axes (Codex #2).** `_structured_input`'s
   SUCCESS branch sets `empty_declared = (obs.get("result_empty") is True)` AND the usual
   `deliverable_present` (True iff verifier-confirmed, else False), and passes both to `classify_call` —
   which already resolves the combination: `empty + deliverable(verified) → INDETERMINATE` (honest
   conflict, not silently suppressed), `empty + not-verified → EMPTY_RESULT`, `not-empty → unchanged`.
   No precedence inversion, no new conflict logic. `result_empty` is a generic bridge-read obs fact
   exactly like the existing `error_kind`/`attribution` keys the tools already stamp for the bridge — so
   this follows established precedent and the "byte-identical" promise is the SAME one those keys made
   (additive obs fact; no persisted record or consumer changes; axis still gated by
   `NMEM_SYM_OUTCOME_AXIS`). (Codex #3: the promise is scoped to persisted outputs + consumer behavior,
   not "the in-memory obs dict has no extra key" — consistent with how `error_kind` was added.)
3. **No consumer/gate change here.** `empty_result` is EVIDENCE for a completion contract, not a block
   (Codex #4): for a `lookup` an empty = not-found = *unsatisfied*; for a `negative_search` an empty =
   *satisfied* (the Phase-2 inversion). The gate interpreting it per task_type — and repointing from the
   run-level class to the goal's CALL-level `empty_result` evidence — is **prerequisite #2**, after this
   accumulates and is audited for correctness (Codex #7: audit sampled new empty rows for valid-negative
   vs wrong-scope/stale/conflict, not just emission counts).

## Reconciled invariants
- Flag-off (`NMEM_SYM_OUTCOME_AXIS` off) → no axis built; the `result_empty` obs fact is inert (same
  posture as `error_kind`). No persisted record or consumer changes.
- A tool error / timeout / not-found-path / truncation / skipped-large / incomplete scan NEVER declares
  `result_empty` → never `empty_result` (stays error/indeterminate/success_no_deliverable).
- `result_empty` honored only on a clean success; a verifier-confirmed deliverable + empty → `INDETERMINATE`
  (conflict surfaced, Codex #2), never a false empty.
- No run-level `empty_result` (Codex #1); `run_finalize`/`resolve_run_terminal` byte-identical.
- Empty is scoped to the queried READABLE scope (lookup not-found within roots); negative_search
  scope-proof is explicitly out (unchanged from Phase-2 residual).

## Codex critique → disposition (7 findings)
| # | Sev | Finding | Disposition |
|---|---|---|---|
| 1 | P1 | "ALL children empty" ≠ run completed empty (fabricates completion) | **Folded** — DROP run-level `COMPLETED_EMPTY`; call-level only |
| 2 | P1 | "verifier wins" vs "conflict→INDETERMINATE" incompatible if empty suppressed | **Folded** — pass BOTH empty_declared + deliverable_present; `classify_call` resolves (empty+verified→INDETERMINATE) |
| 3 | P1 | Unconditional obs key ≠ byte-identical | **Folded (scoped)** — follow the existing `error_kind` obs-fact precedent; promise scoped to persisted outputs + consumers (unchanged); axis still gated |
| 4 | P1 | empty_result isn't a universal closure-block signal | **Folded** — empty is contract-EVIDENCE; gate interprets per task_type (lookup→unsatisfied, negative_search→satisfied); deferred to prereq-2 |
| 5 | P2 | tool boolean doesn't define authority/scope | **Folded** — tool declares empty ONLY on complete coverage (not incomplete/truncated/timed-out), using facts it already computes; scoped to readable roots |
| 6 | P2 | ALL-empty run rule may miss the motivating runs | **Moot** — run-level dropped (#1); measure CALL-level coverage |
| 7 | P2 | emission count ≠ correctness | **Folded** — validation audits a SAMPLE of new empty rows for correctness, not just counts |

---
## (Original design — superseded parts kept for the record; run-level part C is DROPPED per Codex #1)

Status: **DESIGN** (2026-10-04, Claude; Codex design-critique PENDING). A Bucket-2 producer fix that is
**prerequisite #1 for Bucket-5 Phase-3 Stage C** (evidence-gated closure). Stage-B audit of the Phase-3
close-gate shadow (Michelle, 262 obs / 24 would-block) found the gate mechanically correct but **unsafe
to enforce** because its block signal is the producer's `success_no_deliverable`, which the data shows is
a *catch-all* conflating three different realities — genuine announcement, real-but-unmeasured
completion, and honest searched-nothing — because **the producer emits `empty_result` exactly zero times**
(7,400+ envelopes on Michelle: `success_no_deliverable` 6,105, `success_with_deliverable` 249, errors,
`indeterminate`; never `empty_result`). This fix makes the honest-negative signal real so a later gate
can block on it instead of the ambiguous catch-all. It also unblocks Phase-2's `lookup`-vs-
`negative_search` inversion (which has stayed `negative_search=0` live partly because the empty signal
never arrives).

## Why `empty_result` never fires today (root cause, read from the code)
- `outcome_bridge._structured_input` only yields `EMPTY_RESULT` when `ClassificationInput.empty_declared`
  is True (`outcomes.classify_call` requires it). The bridge's SUCCESS branch never sets it — a clean
  tool run with no matches falls to `deliverable_present=False` → `success_no_deliverable`.
- The design was deliberate: *"EMPTY_RESULT needs a tool's declared empty-contract fact, which does not
  exist yet"* — a bare `count==0` is explicitly NOT trusted (a 0 could be a parse miss, a wrong path, a
  truncation). The missing piece is a **tool-declared empty fact**.
- `run_finalize` has no `empty_result` path at all — no `TerminalCause` maps to it; a coarse-complete
  pursuit is `COMPLETED_UNVERIFIED` → `success_no_deliverable`.

## The fix — three conservative, additive parts

### A. Tool-declared empty fact (the trusted signal)
The search/lookup tools that return a result SET stamp one structured boolean on their observations when
the tool **ran successfully and its result set is authoritatively empty** — its own contract, not an
inferred count:
- `project_grep` → no matching lines; `project_find_files` → no matching files; `repo_list_dir` → an
  empty directory (listed OK, zero entries); `code_symbols`/symbol search → zero symbols.
- Contract key: `observations["result_empty"] = True`. Set ONLY on a clean success with a genuinely
  empty result set; NEVER on an error, timeout, not-found-path, truncation, or partial read (those are
  already `error`/`indeterminate` and must stay so). A tool that can't distinguish "ran, empty" from
  "couldn't run" does NOT stamp it (absence → unchanged `success_no_deliverable`, the safe default).
- It is a *factual descriptor* like the existing always-stamped `exit`/`counts`/`timed_out` facts the
  bridge already reads — stamped unconditionally (not flag-gated); additive (an extra obs key other
  consumers ignore). Flag-off invariance is preserved because the AXIS (which reads it) only emits under
  `NMEM_SYM_OUTCOME_AXIS`; with the axis off the key is inert.

### B. Call-level classification (bridge)
`_structured_input`: on a SUCCESS that is NOT verifier-confirmed, if `obs.get("result_empty") is True`
→ `ClassificationInput(COMPLETED, empty_declared=True)` → `classify_call` returns `EMPTY_RESULT`. Strict
`is True` (not truthiness). Precedence unchanged: errors/denial/timeout/verifier all still win first; a
verifier-confirmed deliverable (`r.verified is True`) still wins over empty (a conflicting
empty+deliverable is already `INDETERMINATE` in `classify_call`). So empty is only reached on an
otherwise-plain success — exactly the gap.

### C. Run-level aggregation (new terminal cause)
Add `TerminalCause.COMPLETED_EMPTY` → `run_finalize` maps it to `OutcomeClass.EMPTY_RESULT`
(`Progress.NONE`). `outcome_axis.resolve_run_terminal` emits it under a **strict, conservative**
condition — only when the run genuinely did nothing but come up empty:
- no selector-error, not cancelled, no trusted denial, no budget/transient stop, **no error child**, no
  remaining terminal blocker, and no selector verdict (the existing coarse-success fall-through), AND
- the history is non-empty AND **every** child call is `empty_result` (all substantive work was a
  declared-empty search), AND no deliverable was established.
- Any MIX (an empty search + a navigation/read call that wasn't empty) stays `COMPLETED_UNVERIFIED` →
  `success_no_deliverable`. This is deliberately narrow: a run only becomes `empty_result` when it is
  *purely* empty, so we never relabel a mixed pursuit. It aggregates the children's OWN declared-empty
  facts (not an invented run fact — consistent with run_finalize's "don't fabricate run facts" rule,
  which forbids promoting a child DENIAL to a wall or denting from incidental errors, not forbidding a
  faithful all-empty roll-up).

## What this intentionally does NOT do
- It does not change any consumer. The axis is still shadow (`NMEM_SYM_OUTCOME_AXIS`); competence/lease/
  give-up are unaffected. The Phase-3 close-gate stays MEASURE-ONLY.
- It does not re-tune the gate. Switching the gate's block trigger from `success_no_deliverable` to
  `empty_result` (and excluding the meta/"Establish: failure/…" mis-typed objectives) is **prerequisite
  #2**, a separate sym slice done after this producer change has accumulated fresh shadow data showing
  `empty_result` actually fires on Michelle's real lookups.
- It does not touch the legacy recovery classification (`execution_kernel.classify`/`_build_blocker`) —
  that stays the escalation ladder, per the standing Bucket-2 boundary.

## Rollout / validation
1. Build A+B+C (nmem-act core pure + tested; host tool stamps additive).
2. Codex code-review → fold.
3. Deploy to Michelle (code change, `docker restart`; `NMEM_SYM_OUTCOME_AXIS` already on). Flag-off
   (axis off) is byte-identical; with the axis on, `empty_result` rows should now appear.
4. Re-read the outcome_evidence class histogram + the close-gate shadow: confirm `empty_result` now
   fires on her real searched-nothing lookups (e.g. #4354 epsilon/threshold, #4600 PAT search), and that
   it is a MINORITY carve-out of the former `success_no_deliverable` mass (not an over-claim).
5. THEN prerequisite #2 (gate tightening) + a fresh Stage-B audit → Stage C enforce.

## Invariants / acceptance
- Flag-off (`NMEM_SYM_OUTCOME_AXIS` off) → byte-identical (axis not built; the obs key is inert).
- A tool error/timeout/not-found/truncation NEVER becomes `empty_result` (stays error/indeterminate).
- `result_empty` only honored on a clean, non-verified success; verifier-confirmed deliverable still wins.
- Run `empty_result` ONLY when every child is `empty_result` and the run otherwise coarse-completed with
  no deliverable; any mix stays `success_no_deliverable`.
- `empty_declared` without COMPLETED stays `INDETERMINATE` (existing `classify_call` guard, unchanged).
- Pure nmem-act functions still never raise on malformed input.

## Open questions (for Codex)
- Is `result_empty` the right contract, or should a tool emit a structured `{ran: true, matches: 0}` the
  bridge interprets (so the trust boundary is explicit)? Leaning boolean-the-tool-owns for simplicity.
- Run-level: is "ALL children empty" too strict (a single navigation call defeats it)? Alternative:
  "all DELIVERABLE-BEARING-intent children empty, ignoring pure-navigation calls" — but that needs a
  per-tool intent tag we don't have; ALL-empty is the conservative, no-new-taxonomy choice for slice 1.
- Which exact host tools must stamp it for Michelle's lookup population (grep/find/list_dir/symbols) —
  confirm the handler return shape exposes a trustworthy empty from the code.
