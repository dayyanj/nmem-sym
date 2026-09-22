# 28 — nmem core: skills lifecycle & reinforcement (Round 5)

File: [skills.py](../../../nmem/src/nmem/skills.py) (`SkillStore`), with
[autonomy.py](../../../nmem/src/nmem/autonomy.py), [prompt.py](../../../nmem/src/nmem/prompt.py); mirrors
into nmem-sym procedures via `bridge.reinforce_skill`.

## Verdict: the skill reward signal reaches the *prompt text* but never the *ranking* — on both sides.

R2 doc 11 found the sym-procedure ranking ignores LTP/LTD. **This doc finds the nmem side has the same
disease at the source:** `find()` cannot let a reward signal change which skill is surfaced. So the
whole skill/procedure learning→retrieval loop is broken end-to-end.

## Findings

### BUG — HIGH — `find()` ranking ignores the reward signal entirely
`success_count` appears in **no** `ORDER BY`. Both modes rank by *attempts* + cosine
([skills.py:305-311](../../../nmem/src/nmem/skills.py#L305)):
- default: `"(trial_count > 0) DESC, trigger_embedding <=> vec"`
- "salience" mode: `"(trigger_embedding <=> vec) - :salience_w * ln(trial_count + 1)"`

So a skill that failed **10/10** (`success_count=0, trial_count=10`) *outranks* a `1/1` success. The
prompt then prints "reliability: 0/10" ([prompt.py:179](../../../nmem/src/nmem/prompt.py#L179)) — but the
bad skill was already surfaced above the good one. The reward reaches the text, never the order.

### BUG — HIGH — the `salience` column is never read by `find()`; decay cannot demote
Config calls it "salience ranking" ([config.py:663](../../../nmem/src/nmem/config.py#L663)) but the "salience"
order clause uses `ln(trial_count+1)`, **not** `salience`. The `salience` column is read only by the
retire query (`salience <= :retire_at`, [skills.py:493](../../../nmem/src/nmem/skills.py#L493)). So
decaying a skill's salience changes its retrieval rank by **exactly nothing** — decay ages uniformly and
can only *retire* `worked=true AND trial_count<=1` one-offs. It can never demote a bad skill.

### UNCLOSED LOOP — HIGH — the autonomous act→learn loop never reinforces (confirms R4-9 at the source)
Grep of `reinforce(` callers: only `record()`'s dedup branches and the manual `memory_skill_reinforce`
MCP tool. The autonomy path `_maybe_capture_skill` only calls `record(..., worked=True)`
([autonomy.py:180-182](../../../nmem/src/nmem/autonomy.py#L180)); nothing feeds real outcomes back. So
`success_count`/`trial_count` move only when a *new* record happens to collide via canonical-key (default
off) or ≥0.85 cosine — never from "this surfaced skill actually worked/failed."

### BUG — MED — `reinforce()` overwrites `worked` with the last outcome → failures immortal
`row.worked = success` unconditionally ([skills.py:395](../../../nmem/src/nmem/skills.py#L395)). One failed
reinforcement flips a proven skill to `worked=false`, which the retire query then **exempts from
retirement forever** (`WHERE worked = true`, [skills.py:490](../../../nmem/src/nmem/skills.py#L490)).
Combined with the salience-never-demotes bug, a repeatedly-failing skill is never demoted **and** never
retired **and** is still surfaced by cosine.

### BUG — MED — dedup/coalescing ignores `agent_id` while `find()` enforces it (another owner-scope split)
`_find_by_canonical_key` / `_find_duplicate` ([skills.py:695-745](../../../nmem/src/nmem/skills.py#L695))
accept `agent_id` but never use it in SQL (only `project_scope`), so agent A's `record()` can coalesce
into and `reinforce()` agent **B's** active skill in the same scope and return B's row to A. Yet `find()`
filters `agent_id = :agent_id OR agent_id IS NULL` ([skills.py:294](../../../nmem/src/nmem/skills.py#L294)).
**This is a second instance of the R3-2 "write≠read owner-scope split" class** — cross-agent skill
contamination in a shared/hive DB.

### UNCLOSED LOOP — MED — auto-capture hardcodes `worked=True`; failures never captured
[autonomy.py:181](../../../nmem/src/nmem/autonomy.py#L181). Every auto-captured skill sits at `1/1`
forever (no later correction, per the loop above), so the "reliability" field is meaningless and — per
the ranking bugs — ordering degenerates to pure cosine.

### UNCLOSED LOOP — LOW — `salience` machinery is write-only w.r.t. behaviour; skill.* events largely unconsumed
`reinforce()` boosts salience on success and decay fades it, but nothing reads it except the retire gate
(above). And `skill.recorded`/`skill.reinforced`/`skill.superseded` have no in-tree subscriber (only
`skill.chronic` is wired). Public host-event surface, so possibly intentional — but the reinforcement/
supersede signals dead-end at emit.

## The forward mirror is intact but lands on dead ground
`reinforce()` **does** call `self._backend.reinforce_skill(sym_id, success)`
([skills.py:420](../../../nmem/src/nmem/skills.py#L420)) → sym `reinforce_procedure` (LTP/LTD). So the
nmem→sym plasticity write works — but (a) it's rarely driven (the loop above), and (b) the sym-side
retrieval ignores that plasticity (R2 doc 11). **Both ranking functions, on both sides, structurally
refuse to let the reward signal change which skill/procedure is surfaced.** This is the single most
consistent learning dead-end in the whole system: the machinery to record success exists at every layer;
no layer's retrieval consults it.
