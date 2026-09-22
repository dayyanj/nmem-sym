# 03 — Hypothesis formation / verification / falsification

File: [hypothesis.py](../../src/nmem_sym/hypothesis.py) (4106 lines); grounding is driven from
dreamstate + the uncertainty drive (`_do_verification`, `_verify_hypothesis_target`,
`_retire_unfalsifiable` in [bridge.py](../../src/nmem_sym/bridge.py)).

This is the headline subsystem ("forming hypothesis"). It is the area of most recent churn
(migrations 032/034/035, the last four commits). **I read this one myself** rather than delegating.

## Learning-closure — what IS closed (verified)

- **Grounding → belief change → activation.** `auto_ground_hypotheses`
  ([hypothesis.py:1100](../../src/nmem_sym/hypothesis.py#L1100)) accumulates confirming/refuting
  evidence per predicate; at threshold it transitions `grounded` → `_apply_plasticity(apply_ltd=False)`
  (LTP) or `disputed` → LTD ([hypothesis.py:1261-1288](../../src/nmem_sym/hypothesis.py#L1261)).
  LTP/LTD mutate `symbol_edges` weights read by `spread_activation`. **Genuinely closed.**
- **"Disputed" is now reachable.** The predicate carries a separate `refute_when` observation
  ([hypothesis.py:342-379](../../src/nmem_sym/hypothesis.py#L342)); refutation wins ties
  ([hypothesis.py:1254-1258](../../src/nmem_sym/hypothesis.py#L1254)). `hypothesis_grounding_llm_enabled`
  (default **on** since 2026-09-14) lets the LLM judge distinguish confirm/refute/irrelevant — the
  fix that turned "0 disputed EVER" into real belief revision.
- **Fair rotation** (migration 029) is in place: the periodic sweep orders by
  `last_grounding_check_at NULLS FIRST` and stamps the whole batch
  ([hypothesis.py:1325-1344](../../src/nmem_sym/hypothesis.py#L1325)) — no head-of-line starvation.
- **Verdict-yield → generation throttle.** `learning_yield_rate` (verdicts earned per run) feeds
  the dreamstate gain budget ([dreamstate.py:553-583](../../src/nmem_sym/dreamstate.py#L553)) to
  skip a low-return hypothesis generator. **Closed but gated off:**
  `dreamstate_gain_yield_from_verdicts=False` by default (config note: "DEFAULT OFF pending correct
  accounting" — the per-run denominator still undercounts). So today hypothesis-generation volume is
  **not** throttled by learning yield — F25 (generation runaway) remains open by default.

## Findings

### ⚠️ CORRECTED IN ROUND 3 (code moved) — migration 035 is now mostly wired; the lapse half is structurally dead
> **Round 1 said this was "unbuilt." That is no longer true.** Commit **5f3b43f "A1 watcher — feed
> the refuting side, and separate lapse from error"** landed *after* the R1 read (the session started
> at `c91fe41`). Re-verified against current HEAD:
>
> - **Refute-by-silence — NOW BUILT + WIRED.** `expire_hypotheses_past_horizon`
>   ([hypothesis.py:1008](../../src/nmem_sym/hypothesis.py#L1008)) selects `status='speculative' AND
>   horizon_at <= NOW()` with no confirming evidence and a falsifiable predicate, transitions to
>   `disputed` with `closure_reason='refuted_by_silence'`, and is called every dreamstate cycle
>   ([dreamstate.py:1109](../../src/nmem_sym/dreamstate.py#L1109)). It correctly applies **no LTD**
>   (silence is weaker evidence). Working.
> - `closure_reason`, `valid_from`, `valid_until` are all read/written now. My R1 grep predated the commit.
>
> **NEW BUG — MED/HIGH — the lapse (`lapsed_regime_change`) half can never fire.**
> `lapse_hypotheses_no_longer_holding` ([hypothesis.py:1076](../../src/nmem_sym/hypothesis.py#L1076))
> selects `status='grounded' AND valid_until IS NULL AND evidence_refuting >= hypothesis_refutation_threshold`
> (default 3). But **nothing ever raises `evidence_refuting` on a grounded row**:
> - the grounding watcher (`auto_ground_hypotheses`) that increments `evidence_refuting`
>   ([hypothesis.py:1382](../../src/nmem_sym/hypothesis.py#L1382)) fetches **only `status='speculative'`**;
> - `observe_hypothesis_evidence(supports=False)` ([api.py:937](../../src/nmem_sym/api.py#L937)) merely
>   writes an LTM row for that *speculative-only* watcher to pick up — it does not touch a grounded
>   hypothesis's counter;
> - there is **no grounded→speculative re-open path** (`update_hypothesis_status` never sets
>   `speculative`).
>
> And by the grounding rule itself, a row can only reach `grounded` when `evidence_refuting <
> refutation_threshold`. So the lapse predicate `evidence_refuting >= 3` is satisfied by **zero grounded
> rows, always** — the entire "the world moved on, and I was right at the time" distinction that
> migration 035 was built to express is unreachable on the grounded side. Fix: either let a later
> refuting observation re-open/accumulate against a grounded belief, or drive the lapse sweep off a
> different signal (e.g. its edges LTD'd below a floor, or its `horizon_at` re-armed post-grounding).

### PATHOLOGY / MED — an unfalsifiable speculation's concern can still never discharge (default config)
The config documents the measured failure ([config.py:356](../../src/nmem_sym/config.py#L356)):
six unfalsifiable speculations sat pinned at max pressure, won arbitration ~always, and minted the
same dead goal 225 times. Three mitigations exist; **by default only one is active:**
- Goal dedup (**on**) — stops the 225-copy goal spam, but NOT the pressure pin (the concern still
  wins arbitration each cycle).
- D4 give-up (`_retire_unfalsifiable`, archives + ledgers `unfalsified`) — **wired but off**:
  `uncertainty_giveup_attempts=0` ("never give up") by default.
- Horizon refute-by-silence — **now built** (R3 correction above), BUT it only bites a *falsifiable*
  predicate with a `horizon_at`; the pathological michelle claims were **unfalsifiable** (no
  `refute_when` → `horizon_at` NULL → `predicate_horizon` returns None), so the horizon sweep skips
  exactly the class of claim that caused the pin. It does not rescue the unfalsifiable case.

So out of the box, an *unfalsifiable* claim's concern can still never reach a terminal state and keeps
consuming the uncertainty drive's action slot (refute-by-silence deliberately won't touch it, and D4
is off). **Recommend setting `uncertainty_giveup_attempts` ~5-10 in any real deployment** — it remains
the only terminal state for an unfalsifiable speculation.

### UNCLOSED LOOP — MED — the "is this loop learning?" metrics never modulate behaviour
The Phase-0 honesty metrics — `self_confirmation_stats`, `self_model_endpoint_rate`,
`unfalsifiable_predicate_rate`, `ledger_rates` — are consumed **only** inside `hypothesis_stats`
([hypothesis.py:2748-2799](../../src/nmem_sym/hypothesis.py#L2748)), which feeds:
(a) the diagnostic MCP tool `memory_hypothesis_stats` (human/agent-facing), and
(b) `self_model.collect_stats` ([self_model.py:571](../../src/nmem_sym/self_model.py#L571)) → the
self-model snapshot — which **dead-ends at the broken `update_cached_stats` bridge** (see the HIGH
finding in `04-prediction-surprise-appraisal.md`). So the system's own measure of whether its
hypothesis loop is *actually* learning (vs self-confirming) never reaches any decision or drive.
This is by-design instrumentation, but with the snapshot→interoception bridge dead it is
strictly observation-only.

### OBSERVATION — self-confirmation is still a large share of grounding evidence
The config concedes ([config.py:214](../../src/nmem_sym/config.py#L214)) that on Michelle "93% of
grounding evidence is the agent's own prior hypotheses" — i.e. the loop partly grounds itself. This
is called out as a Phase-1 follow-up (stop self-confirmed evidence from grounding). Recording it
here so the LTP applied on such groundings is understood to be partly self-reinforcing, not
world-anchored.

## What I verified
- `horizon_at` referenced only at [hypothesis.py:956](../../src/nmem_sym/hypothesis.py#L956) (INSERT);
  `valid_from`/`valid_until`/`closure_reason`/`refuted_by_silence`/`lapsed_regime_change` — zero
  Python references (grep across `src/nmem_sym/*.py`).
- `predicate_horizon` returns non-NULL only for `falsifiable && temporal_scope != point`
  ([hypothesis.py:385-405](../../src/nmem_sym/hypothesis.py#L385)); `falsifiable = bool(refute_when)`,
  which the generator prompt requires ([hypothesis.py:100,147](../../src/nmem_sym/hypothesis.py#L100)).
- `learning_yield_rate` → gain budget consumer ([dreamstate.py:553](../../src/nmem_sym/dreamstate.py#L553));
  gate `dreamstate_gain_yield_from_verdicts` default False.
- LTP/LTD → `plasticity` → `symbol_edges` → `spread_activation` (chain confirmed in doc 04).
