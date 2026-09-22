# 18 — planning / remedy / failures / postmortem internals (Round 3)

Files: [planning.py](../../src/nmem_sym/planning.py), [remedy.py](../../src/nmem_sym/remedy.py),
[failures.py](../../src/nmem_sym/failures.py), [postmortem.py](../../src/nmem_sym/postmortem.py),
[proposals.py](../../src/nmem_sym/proposals.py); host consumer
[nmem lessons.py](../../../nmem/src/nmem/agent_core/lessons.py) (this is where `recall_lessons` lives —
`proposals.py` is the edge-type-proposal CLI, not proposal ranking).

> These are NEW internal findings; the goal *lifecycle* defects are in R1 doc 06 (not repeated).

## Findings

### BUG — HIGH — failure-memory `agent_id` write ≠ read split (breaks failure learning for hive agents)
The raw failure write `_record_failure_from_outcome` → `record_failure(...)` passes **no `agent_id`**,
so it defaults to `""` ([bridge.py:4460](../../src/nmem_sym/bridge.py#L4460), [failures.py:187](../../src/nmem_sym/failures.py#L187)).
But distillation writes with the owner (`agent_id=self.effective_owner()`,
[bridge.py:6849](../../src/nmem_sym/bridge.py#L6849)) and `recall_lessons` reads with the owner
([lessons.py:71](../../../nmem/src/nmem/agent_core/lessons.py#L71)). The UNIQUE key is
`(agent_id, situation_key)` ([failures.py:48](../../src/nmem_sym/failures.py#L48)). For any **hive
agent** (non-empty `effective_owner`, e.g. michelle):
- distillation's ON-CONFLICT never matches the raw `''` row → it **INSERTs a second row**, defeating the
  `bump_seen=False` "no double-count" design ([failures.py:68](../../src/nmem_sym/failures.py#L68),
  [postmortem.py:265](../../src/nmem_sym/postmortem.py#L265)); and
- the raw `''` rows never receive a distilled `recovery_action`/`preventative_rule`.

The `effective_owner` docstring ([bridge.py:1556](../../src/nmem_sym/bridge.py#L1556)) explicitly warns
against exactly this "write≠read split… the systemic attribution bug." **Scope:** isolated
single-owner agents (owner `''`) are unaffected; hive agents are. Fix: pass
`agent_id=self.effective_owner()` in the raw write.

### BUG — MED — `_surface_analogous_failures` reads the wrong owner bucket (same split, read side)
`find_analogous_failures(self._graph.pool, embedder, query)` passes **no `agent_id`** → `""`
([bridge.py:7405](../../src/nmem_sym/bridge.py#L7405)), so under owner scoping the distilled
(owner-keyed) lessons are invisible and the `recovery_action`/`preventative_rule` branches
([bridge.py:7413](../../src/nmem_sym/bridge.py#L7413)) can essentially never fire. The parallel
`lessons.py:71` read *does* pass `agent_id` — so the two negative-transfer read paths disagree.

### UNCLOSED LOOP — HIGH — reopened-goal lesson stash is write-only; the planner never reads it
`remedy._retry_differently` writes `preventative_rule`/`recovery_action` into `source_ref.postmortem`
([remedy.py:139-154](../../src/nmem_sym/remedy.py#L139)), and the module docstring + config claim it's
stashed "so the planner sees it." It doesn't: `try_plan_goal`/`plan_goal_llm`
([planning.py:398-531](../../src/nmem_sym/planning.py#L398)) build the prompt from **objective +
capability catalogue only** — nothing reads `source_ref->'postmortem'`. The only consumer of those JSON
keys is the reopen SQL's own `replan_count` cap. So a `retry_differently` re-plan is "lesson-informed"
only via the separate `find_analogous_failures` path — which is itself broken by the two findings above.
Net: the wrong-strategy remedy loop does not actually carry its lesson into the next plan.

### BUG — LOW — `symbol_failures.failure_class` and `.remedy` are write-only columns
No reader anywhere outside the write/derivation sites (grep). `Failure.remedy` is populated
([failures.py:167](../../src/nmem_sym/failures.py#L167)) but the recall formatters
([lessons.py:73](../../../nmem/src/nmem/agent_core/lessons.py#L73), [bridge.py:7411](../../src/nmem_sym/bridge.py#L7411))
use only `reason_failed`/`recovery_action`/`preventative_rule`. The remedy is acted on live via an
in-memory variable in `distill_failures`, never by reading the stored column.

### BUG — LOW/MED — `_catch_all_plan` can self-reject via its own hardcoded args
`_catch_all_plan` emits `args={"objective": objective}` ([planning.py:478](../../src/nmem_sym/planning.py#L478)),
then `validate_plan` schema-checks those args against the host's catch-all `action_schema`. If that
schema doesn't declare `objective` (or `required`s other keys / `additionalProperties:false`), the
deterministic bind is **rejected → silent defer**. The deterministic path assumes a schema shape it
does not control.

### BUG — LOW — `validate_plan` doesn't enforce the ordering invariant it documents
The docstring ([planning.py:330](../../src/nmem_sym/planning.py#L330)) says `depends_on` may reference
"only real, earlier-declared indices," but the check ([planning.py:366-393](../../src/nmem_sym/planning.py#L366))
only tests set-membership + self-dep + acyclicity — a **forward** reference to a later index is accepted.
Harmless while G2b execution is unbuilt (R1 doc 06), but the promised invariant isn't enforced.

## Checked clean (no bug)
`_worth_it` gate direction (`benefit/cost >= ceiling`, not inverted); `_auto_execute_ok` risk/money/
allowlist checks; `RemedyLLMUnavailable → "error"` routing consistent with `_COMPETENCE_NON_ATTEMPT`;
`descriptor_hash` normalization; the `_UPSERT_SQL` distilled-lesson preserve CASEs; `proposals.py`
edge-type promotion (best-effort per-row, dedup by `(domain, proposed_label)`).
