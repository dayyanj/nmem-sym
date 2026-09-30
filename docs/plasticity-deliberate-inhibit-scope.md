# Scope — Deliberate plasticity over the hypothesis, boundary, and pursuit layers

**Status:** BUILT (A→B→C, 2026-09-30). Full suites green: nmem-act 222, nmem-sym 3313 (+25 skip), nmem 6.
**AS-BUILT summary:**
- **Phase A** — `evaluate_hypothesis` native Action in `nmem/agent_core/plasticity_tools.py` (MUTATING,
  autonomy-gated); decisive verdicts route through `graph.confirm/refute_hypothesis` (LTP/LTD on path edges,
  the A2 fix). Discoverable via `find_tools` (in both registries via `plasticity_actions`).
- **Phase B** — `nmem_sym/boundary_verbs.py`: `lift_boundary` (reuses `giveup.clear_boundary`),
  `list_boundaries` (READ_ONLY, reuses `giveup.active_giveups`), `reopen_goal` (supersedes an `unsupported`
  feasibility verdict with `unknown` + re-activates; FAIL-CLOSED on PROTECT/obligation).
- **Phase C** — `inhibit_pursuit` (C1+C2, in `boundary_verbs.py`: terminalize + topic-wall + cascade;
  FAIL-CLOSED on PROTECT/obligation) + **C3 live-cancel**: `nmem_act/pursuit_cancel.py` registry, executor
  polls it between steps (`tool_calling.py`, inert unless a cancel is requested → byte-identical),
  `ActionProposal.goal_id` binds the run, the tool handler raises the flag.
- **Cross-cutting** — awareness block extended (`chat.py`). **DECISIONS:** (1) verbs gated by the per-agent
  `autonomy.allow` list only (no new code flags — consistent with the existing 4 verbs; a dead flag would be
  a stub). (2) Modulate `exclude`-set wiring NOT built here — the verbs reuse the giveup/feasibility/
  hypothesis stores (no parallel futility counter, so §7's "extend not duplicate" holds); honoring a
  suppressed belief at the Modulate decision spine is left as a coordination item for the Modulate lane
  (touching `reflection.py`/`bridge.py`'s composer needs their heads-up). Tests: `test_boundary_verbs.py`
  (nmem-sym), `test_agent_core_plasticity_tools.py` (nmem), `test_tool_calling.py` C3 cases (nmem-act).

---

**Original scope (2026-09-30):**
**Origin:** Two live agents independently hit the same wall while test-driving the curated-plasticity verbs
(`deprioritise_path`/`inhibit`/`consolidate`/`mark_foundational`, see
[integrated-agency-plasticity-design.md](integrated-agency-plasticity-design.md)):
- **Timmy** wanted to reject a causal belief like `web_fetch → Blocked` / `absence-of-capability → Blocked`,
  found it "only present as *hypotheses* or *reasoning paths*, not actual stored connections I can target by
  name," and reached for `memory_hypothesis_evaluate` — which does not load for him.
- **Michelle** wanted `inhibit` to stop an **in-flight pursuit** stuck in a `max_steps` loop; today `inhibit`
  only suspends a **concern** (a drive pressure), which has no reach into a running pursuit.

Both asked for "a first-class inhibit/reject that targets a reasoning-path or hypothesis directly." The
architecture map below shows that ask is **not one object** — it splits into three seams at three layers,
and the current verbs miss all three for different reasons.

---

## 1. The gap, precisely — three layers, one of which is already covered

A "reasoning path" like `web_fetch → Blocked` is not a single durable thing. It exists in up to four forms,
and the deliberate lever needed is different for each:

| Layer | What the belief actually is | Where it lives | Current lever | Gap |
|---|---|---|---|---|
| **L0 — graph edges** | a materialized `causes`/`prevents` edge | `symbol_edges` | `deprioritise_path` (fixed 2026-09-30 for duplicate nodes) | **covered** |
| **L1 — hypothesis** | a speculative causal claim under grounding | `symbol_hypotheses.status` (`speculative→grounded/disputed`) | `memory_hypothesis_evaluate` (exists) | **not reachable** — MCP-server-only, invisible to `find_tools`; and its reject path skips LTD |
| **L2 — boundary / feasibility belief** | "this topic hits `auth:web_fetch`" / "unsupported: capability-gap" | `symbol_giveup_topics` (boundary tag + emb), `goal_feasibility_assessments` (immutable verdict) | none | **no agent lever** — this is the store that actually walled Timmy |
| **L3 — in-flight pursuit** | a running `max_steps` attempt that re-mints on failure | `symbol_goals.status='pursuing'` + nmem-act executor | `inhibit` (concern only), `give_up` (row + topic wall, doesn't stop the coroutine) | **no lever reaches a live pursuit / the re-mint loop** |

**Ephemeral note (why L2 matters more than "reasoning paths"):** the literal "reasoning path" prose the
agent sees is produced by `render_reasoning_paths()`
([activation.py:608](../src/nmem_sym/activation.py); "pure over the activation result — no DB") and is
**regenerated every recall from `symbol_edges`** — there is nothing persistent to delete. So the only durable
handles are L0 (edge weights, covered), L1 (hypothesis status), and L2 (boundary/feasibility rows). **The
belief that actually broke Timmy was an L2 boundary wall (`auth:web_fetch` in `symbol_giveup_topics`) plus a
`capability-gap` feasibility verdict — neither is an edge, which is exactly why `deprioritise_path` reported
`no_edge`.**

---

## 2. Why the current verbs miss (grounded)

- **`deprioritise_path`** (`plasticity_verbs.py:61`) resolves labels → `symbol_nodes` and de-weights matching
  `symbol_edges` via `apply_ltd(cause="deliberate")`. Correct for L0; returns `no_edge` for L1/L2 because
  there is no edge.
- **`memory_hypothesis_evaluate`** (`nmem-sym/src/nmem_sym/mcp_tools.py:243-311`, registered `:518`) can flip
  a hypothesis (`decisive_refute → update_hypothesis(status="disputed")`) or append evidence
  (`refutes → observe_hypothesis_evidence`). **But it is registered only on the nmem-sym FastMCP server**,
  not in the agent_core `ActionRegistry`. `find_tools` ranks over `registry.names()` (the ActionRegistry;
  `nmem/src/nmem/agent_core/tool_router.py:295-329`), so the tool is invisible unless the sym MCP server is
  wired into that agent's host `actors:` block (`agent_registry.py:64-69`). That is the structural reason it
  "does not load" for Timmy. It also carries **no `CapabilityClass`** (semantically mutating, but not
  autonomy-gated), and its `decisive_refute` uses `update_hypothesis` (`api.py:512`) which — unlike
  `refute_hypothesis` (`api.py:951`) — **does not apply LTD to the hypothesis's `path_edges`**, so a
  "rejection" flips the status flag but leaves the underlying edge weights untouched.
- **`inhibit`** (`plasticity_verbs.py:95`) stamps `suspended_until` on one `symbol_concerns` row. Consumed
  only by concern *selection* (`concerns.py:top`→`:618`, `aggregate`→`:601`, `scale_all`→`:396`). It parks a
  drive pressure so it stops firing *new* actions; it has **no reach into a goal or a running pursuit**.
- **`manage_goal give_up`** (`bridge.py:1823-1909`) is the nearest lever: it flips the goal row to
  `abandoned` and walls the topic via `giveup.record_giveup_topic` (`bridge.py:1861`, ~30-day TTL) so the
  producer stops re-minting. But (a) it keys on `goal_id`/`topic_emb`, not a concern key or a boundary tag;
  (b) it deliberately **does not interrupt an in-flight `pursuing` coroutine** — nmem-act keeps stepping to
  `max_steps` regardless (`nmem-act/src/nmem_act/tool_calling.py:292`, cap → `FAILURE` `:470`); (c) it does
  not touch the L2 boundary wall an agent judges to be *false* (it only *adds* walls).

**The L3 loop, mechanically:** a capped pursuit resolves the goal `failed` with `verified=False`; the
actuation sink only discharges the drive when `verified` (`nmem/src/nmem/agent_core/actuation.py:182-187`),
so the concern keeps full pressure and re-fires next tick → a fresh goal → the executor caps again. Nothing
short of the slow boundary-exhaustion ladder (`remedy.py:196-201`) or a manual `give_up` breaks it, and
`give_up` won't stop the running attempt.

---

## 3. Proposed work — three phases, risk-ordered, all flag-gated default-OFF

Every verb lands as a **native agent_core `Action`** in `nmem/src/nmem/agent_core/plasticity_tools.py`
(alongside the existing four), `CapabilityClass.MUTATING`, `Reversibility.RECOVERABLE`, autonomy-allowlisted
per agent — same pattern as `deprioritise_path`. Graph-side logic lands in **new** `nmem_sym` functions to
minimise collision with the concurrent Modulate lane. **Coordination is load-bearing** — see §5.

### Phase A — reach the hypothesis layer (cheapest; unblocks Timmy's literal ask)

**Goal:** give the agent a native, gated `reject_hypothesis` / `evaluate_hypothesis` verb that actually
weakens, and fix the two defects in the existing path.

- **A1 — expose it natively.** Add a `manage_hypothesis` (or `reject_hypothesis`) Action to
  `plasticity_tools.py`, folded into `build_chat_registry` + `build_agent_registry` exactly like
  `plasticity_actions`. Handler resolves `runtime.graph` and calls the sym API. This makes it discoverable by
  `find_tools` for every agent without depending on MCP-actor wiring. (Alternative: wire the sym MCP server
  as a host actor for Timmy — rejected: narrower, per-agent, and leaves the CapabilityClass gap.)
- **A2 — route reject through the plasticity-applying path.** Back the reject with
  `SymbolGraph.refute_hypothesis` (`api.py:951`, applies `apply_ltd(path_edges, cause="contradiction")`) or
  `update_hypothesis_status` + `_apply_plasticity` (`hypothesis.py:1254/2753`) — **not** the bare
  `update_hypothesis` the current `decisive_refute` uses — so a rejection genuinely de-weights the path
  edges, consistent with `deprioritise_path`. Uses the existing `disputed` terminal status + verdict ledger
  (`hypothesis.py:1321`).
- **A3 — classify it.** Give the native Action `CapabilityClass.MUTATING` so it is autonomy-gated (the MCP
  surface never was). Keep `confirms/refutes` (evidence-append, deferred to the grounder) as the default and
  `decisive_*` (immediate flip) behind an explicit argument.
- **Reuse:** `mcp_tools.py:243-311` (semantics), `api.py:920-980`, `hypothesis.py:1254-1323`.
- **Flag:** none new beyond the per-agent `autonomy.allow` entry. **Effort:** S. **Risk:** low (mostly
  wiring; the LTD-on-reject change is a 1-line routing fix with existing test coverage in
  `hypothesis.py`'s suite).

### Phase B — override a false boundary / feasibility belief (highest value; directly undoes the confab class)

**Goal:** the lever that would have let Timmy clear his own confabulated `auth:web_fetch` wall — "I have
verified this limit is false; lift it." This is the store that actually caused the fixation loop, so it is
the highest-leverage verb even though no agent named it precisely (they named the *symptom*).

- **B1 — `lift_boundary(boundary_key | topic)`.** A new `giveup.py` function symmetric to
  `record_giveup_topic` (`giveup.py:161`): expire/delete the matching `symbol_giveup_topics` row(s) (by exact
  `boundary_key` or by cosine match to a topic string, reusing `is_topic_given_up`'s matcher at `:227`), and
  clear the boundary-failure counter (`record_boundary_failure` store). Reversible in spirit — the wall
  re-arms if the failure genuinely recurs.
- **B2 — supersede a feasibility verdict.** `goal_feasibility_assessments` is immutable append-only with a
  `supersedes_id` chain (`goals.py:118`, `record_unsupported:1565`). Add a companion that appends a new
  assessment (`verdict='unknown'`, `assessor_version='agent-override'`, `supersedes_id=<latest>`) so the
  agent's judgment re-opens a goal the kernel had marked `unsupported: capability-gap` — using the existing
  supersession mechanism, never mutating history.
- **B3 — surface it.** A read side (`list_boundaries`) so the agent can see what walls it currently believes
  in before lifting one — the introspection Timmy had to do by hand via raw SQL.
- **Guardrail:** foundational check does not apply (these are not nodes), but B2 must honor the PROTECT/
  obligation goal guard (`bridge.py:1784`) — an agent may not re-open a protected goal it was made to hold.
- **Reuse:** `giveup.py:59-227`, `goals.py:118/1565`, `remedy.py:134-146` (the boundary-tag vocabulary).
- **Flag:** `NMEM_SYM_BOUNDARY_OVERRIDE_ENABLED` (default OFF) + per-agent `autonomy.allow`.
  **Effort:** M. **Risk:** medium — must not let an agent endlessly lift a *true* wall (mitigate: lifting
  resets the counter but a genuine re-failure re-walls immediately; optionally cap lifts-per-topic and log).

### Phase C — inhibit an in-flight pursuit / break the re-mint loop (Michelle's explicit ask)

**Goal:** let the agent stop a `max_steps` thrash without waiting for the boundary-exhaustion ladder. **Break
the cross-cycle re-mint loop rather than kill the live coroutine** — this matches the existing design intent
("let the running attempt finish," `bridge.py:1878-1879`; reapers skip `pursuing`) and avoids a risky
cancellation signal into nmem-act.

- **C1 — `inhibit_pursuit(goal | topic, hours)`.** Compose three existing levers atomically: (a) flip the
  goal out of the re-mint pool (terminalize via the `give_up` claim path, `bridge.py:1841`, which already
  forces `plan_state 'executing'→'failed'`); (b) install a topic wall (`record_giveup_topic`) so the
  producer stops re-minting (`is_topic_given_up`); (c) **suspend the driving concern** so the drive stops
  re-firing — the missing link that `inhibit` today does in isolation but not tied to the goal's topic.
  This closes the `verified=False → no discharge → re-fire` loop (`actuation.py:182-187`) at the
  drive+producer level.
- **C2 — extend `inhibit` to accept a goal/topic, not just a concern key.** Today `inhibit` keys on a
  concern `key`; add resolution from a goal_id or topic so Michelle can name the *pursuit* she means and have
  the right concern suspended.
- **C3 (deferred / bigger) — cooperative live-cancel.** A real interrupt of the running `execute()` loop
  needs a cancel flag the nmem-act `ToolCallingExecutor` polls between steps (`tool_calling.py:292`). This is
  a cross-repo change (nmem-act) and higher risk; scope it separately only if C1+C2 prove insufficient in
  practice (i.e. a single capped attempt is genuinely too expensive to let finish).
- **Reuse:** `plasticity_verbs.py:95` (inhibit), `bridge.py:1823-1909` (give_up claim + topic wall),
  `concerns.py:171` (`is_suspended`), `goals.py:2061` (`mark_goal_pursuing` for the status vocabulary).
- **Flag:** `NMEM_SYM_INHIBIT_PURSUIT_ENABLED` (default OFF) + per-agent `autonomy.allow`.
  **Effort:** M (C1+C2), L (C3). **Risk:** medium for C1+C2 (composes existing reversible levers),
  high for C3 (cross-repo, live-coroutine).

---

## 4. Cross-cutting — honor these at the decision spine (Modulate integration)

Per §7 of [integrated-agency-plasticity-design.md](integrated-agency-plasticity-design.md), these verbs must
**extend Modulate, not build a parallel futility counter.** Concretely:

- A rejected hypothesis / lifted boundary / inhibited pursuit should be **honored at decision time** through
  the existing `exclude` mechanism in `modulate_for_decision` (`reflection.py:815-819`) and the composer
  `reflection_step_propositions` (`bridge.py:5041`, which already passes `exclude=guard_keys`). The natural
  wiring: when an agent inhibits/rejects a belief, add its `(kind, subject)` (or topic key) to the set the
  composer excludes, so the decision spine stops re-injecting the suppressed strategy.
- The **efficacy ledger** (`symbol_self_observations.corrective_efficacy_trials/score`, `record_efficacy`
  `reflection.py:1267`) already tracks whether a corrective strategy helps or hurts, and the efficacy gate
  (`reflection.py:833`) already skips a persistently-hurt strategy. A deliberate `inhibit`/`reject` is the
  **agent-driven** analogue of that autonomous gate — feed it the same ledger so a manually-suppressed path
  and an efficacy-gated one converge, rather than diverging into two mechanisms.
- Do **not** mutate the 2.5 consolidation gate (`reflection.py:1339-1433`) — same discipline the efficacy
  variant already follows.
- **Awareness:** extend the gated awareness block (mirrors the sandbox block, `chat.py`) so the agent knows
  the three new levers exist and how they differ from `deprioritise_path` (edges) and `give_up`
  (abandon a direction).

---

## 5. Coordination & land discipline

- Same rules as the plasticity lane: **new `nmem_sym` modules/functions carry the logic**; edits to hot files
  (`reflection.py`/`bridge.py` composer, `config.py` flags, `plasticity_tools.py`, the two registries) stay
  tiny + additive + flag-inert; land each phase as an isolated commit; **post a heads-up to the Modulate
  workstream** before touching `reflection.py`/`bridge.py`'s decision composer.
- The working tree currently also carries unrelated concurrent-lane changes
  (`reflection.py`/`test_reflection.py`, migration `058_modulate_efficacy.sql`) — **do not sweep those into
  these commits.**
- The `deprioritise_path` duplicate-node fix (2026-09-30) is deployed via the editable mount but **not yet
  committed** — commit it (its file + test only) before starting Phase A so the plasticity module has a clean
  baseline.

## 6. Recommended sequencing & open decisions

**Recommended order: A → B → C.** A is a cheap wiring fix that unblocks Timmy's literal ask and hardens an
existing tool; B is the highest-value verb (it directly undoes the confabulated-self-limit class that caused
the fixation loop); C is Michelle's explicit ask but the most involved and best done once A/B validate the
native-Action + topic-wall patterns.

Decisions to confirm before building:
1. **Which phases, and in what order** — all three, or start with A+B (the two agents' asks are A/L2 and C;
   B is my recommendation as the true root lever). *Recommend: all three, A→B→C.*
2. **L3 depth** — C1+C2 (break the re-mint loop, reversible, in-repo) now, and treat C3 (live-coroutine
   cancel) as a separate later scope? *Recommend: yes — C1+C2 first, C3 only if needed.*
3. **Hypothesis exposure** — native Action (recommended, universal) vs wiring the sym MCP server as Timmy's
   host actor (narrower). *Recommend: native Action.*
4. **Arming** — Michelle + Timmy first (both `full`/tiered already), default-OFF elsewhere, same as the
   existing verbs.
