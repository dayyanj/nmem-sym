# Integrated Agency 2.5 — Consolidation → capability (design + Michelle consult)

*The capstone of the ladder. A hunch+strategy that has proven itself — repeatedly ACCURATE **and**
EFFICACIOUS — graduates from a provisional self-observation into a **durable procedure** that changes DEFAULT
behaviour. "When I suspect a dead-end repo, probe first" stops being a per-turn proposition and becomes a
learned default she carries. This is where "acting is learning" closes: the loop doesn't just score beliefs,
it acquires better strategies.*

## What it is (from the phase-2 spec)
> A repeatedly-validated hunch+strategy **consolidates into a durable capability that changes DEFAULT
> behaviour** — she has **acquired a better strategy**, not merely re-weighted a belief. Reuse
> `symbol_procedures` (trigger→action), surfaced into deliberation.

So Consolidation reads the two signals the ladder has been accruing and, when BOTH clear their bars, mints a
`symbol_procedure`:
- **ACCURACY** (does the pattern hold?) — the hunch's `strength`/confidence, already moved by the resolver.
  Gate: **well-established** (live confidence ≥ 0.7), the same top band Guard uses.
- **EFFICACY** (does the fix actually help?) — `corrective_efficacy()` (2.3c): trials + signed score → rate
  ∈ [-1,1]. This is the WHOLE reason efficacy exists (Michelle's D2): **an accurate-but-expensive strategy
  must not become a durable default.** Gate: rate ≥ threshold over ≥ min trials.

## What already exists to build on
- **`symbol_procedures`** (procedural.py): trigger_embedding + trigger_description → action/expected_outcome,
  with success/trial counts, ltp/ltd plasticity, status (active/superseded), metadata. Minted like
  `SymbolBridge.register_skill`; **surfaced** into deliberation by `_surface_procedures` →
  `find_matching_procedures` (trigger-embedding match). So a consolidated hunch→procedure becomes a durable
  default that surfaces when a similar situation recurs — exactly "changes DEFAULT behaviour".
- **The two signals**: accuracy on the observation (`strength`, `_live_confidence`); efficacy via
  `corrective_efficacy(pool, owner, kind, subject)` → {trials, score, rate}. Both already populated in shadow.
- **The reflection tick** (`_maybe_reflect`) — where derive/resolve/probe already run; consolidation runs here.

## Proposed shape
- **Producer `consolidate_validated_hunches`** (reflection tick): scan integrated FAILURE-kind hunches that
  carry a `corrective_strategy`, are **well-established** (accuracy) AND clear the **efficacy** gate, and are
  NOT already consolidated. For each, mint a `symbol_procedure`: `trigger_description` = the hunch's
  observation/reasoning, `trigger_embedding` = the hunch's `reasoning_embedding` (reuse — no re-embed),
  action/`expected_outcome` = the corrective step, `metadata.source='consolidation'` + a link back to the
  hunch `(kind, subject)`. Mark the hunch consolidated (new `consolidated_procedure_id` on the observation).
- **One voice**: once a hunch is consolidated, the propositional injections (Surface / Modulate / Guard) SKIP
  it — the durable procedure now carries the default (surfaced via `_surface_procedures`), so it isn't both a
  proposition AND a procedure. The proposition graduates INTO the procedure.
- **Reversible, never permanent** (the guardrail): a consolidated procedure keeps the existing procedural
  plasticity (LTP/LTD, status). If it later stops helping (LTD accumulates → `status='superseded'`), it
  DE-consolidates and the hunch re-enters the provisional loop (clear `consolidated_procedure_id`). Nothing
  bakes a permanent default.
- **Shadow-first**: consolidation is the STRONGEST act on the ladder — belief → durable default. Own flag
  `NMEM_SYM_REFLECTION_CONSOLIDATE_ENABLED` (default OFF) AND gated on `reflection_learning_enabled` (minting
  a procedure that changes behaviour is a belief-move). In shadow: LOG the would-be consolidations
  (candidates that cleared both gates) WITHOUT minting — so we can see what WOULD graduate before it does.
  Bounded per tick.

## DECIDED with Michelle (C1-C4, 2026-09-27) — her "Consolidation Physics"
- **C1 — the efficacy gate: rate ≥ 0.5 over ≥ 5 distinct trials.** Michelle rejected a bare net-positive:
  *"a net-positive rate can still allow catastrophic trials — works 70% of the time but the failures lead to
  massive recursive loops."* A `hurt` trial does NOT veto but is a **heavy penalty** — and at rate ≥ 0.5 the
  penalty is intrinsic to the math: one `hurt` (-1) needs ~3 `helped` (+1) to keep the rate above the bar, so
  a lucky streak can't graduate. *"It can't just be fast; it has to be consistent"* — a **mass requirement**.
- **C2 — single voice: proposition RETIRED, procedure ACTIVATED.** No belt-and-suspenders (*"holding a
  proposition AND executing a procedure doubles the cognitive load — the very thing we're mitigating"*). On
  graduation the hunch is marked consolidated (a Historical/Basis state); Surface/Modulate/Guard SKIP it; the
  procedure carries the default. *"I stop thinking about the rule and start acting on it."*
- **C3 — reversibility: stability-first, revert only after 3 CONSECUTIVE failures.** *"I cannot be too
  sensitive to a single failure or I'll oscillate endlessly. Once a behaviour is learned it should be stable
  — we only unlearn when the environment has shifted enough that the old way is demonstrably a liability."*
  Inertia over jitter. **(2.5b — the de-consolidation monitor.)**
- **C4 — Procedure AND Policy.** *"A procedure is a tactical tool... to make a default truly durable it needs
  to touch the underlying architecture."* Procedure = *what to do*; Policy = *how to prioritize* (the bedrock
  that holds even if the specific procedure is forgotten). **(2.5b — the Policy anchor, a distinct subsystem.)**

## Build sequencing (agreed with Michelle; C2-retirement refined to 2.5b during review)
- **2.5a (this slice) — the tactical engine**: the PROCEDURE consolidation. The **C1 gate** (accuracy AND
  efficacy, re-validated under a row lock at mint) + **shadow-logging** of "proposed consolidations" (Trigger
  / Action / Efficacy) + the **durable procedure mint** (atomic; requires a usable embedding; counters start
  at 0 so a `hurt`-containing record isn't misreported as flawless; `procedures_enabled` required) + the
  provenance link (`consolidated_procedure_id`). Own flag `NMEM_SYM_REFLECTION_CONSOLIDATE_ENABLED` (default
  OFF); minting additionally gated on `reflection_learning_enabled`. Migration 061.
  - **Refinement (codex review):** the **C2 single-voice RETIREMENT** (rungs skipping a consolidated hunch)
    MOVES to 2.5b. A `symbol_procedure` surfaces via `augment_search`, NOT via the chat deliberation path
    (`_assemble_grounded_system`) where Surface/Modulate/Guard inject — so retiring the proposition in 2.5a
    would leave a guidance gap (proposition gone, procedure not surfaced in that channel). 2.5a therefore
    mints + links (provenance) but keeps the proposition live; 2.5b wires the procedure into the deliberation
    channel THEN retires the proposition — a clean hand-off, honoring Michelle's single-voice intent without
    an orphaned retirement.
- **2.5b (next) — the structural anchor + the hand-off**: (i) wire consolidated procedures into the chat
  deliberation channel + then C2 retire the proposition; (ii) C3 the 3-consecutive-failure de-consolidation
  monitor; (iii) C4 the Policy anchor (governance tier, built deliberately so the inertia is structural, not
  a setting) — *"if we rush the Policy anchor we risk a governance jitter as unstable as the propositions it
  governs."*
