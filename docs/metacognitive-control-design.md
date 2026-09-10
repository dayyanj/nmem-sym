# Metacognitive Control & Causal Self-Model (Levels 4–7)

**Status:** Design-only. No code. Supersedes nothing; extends the drive/relief
(`pressure-handling-design.md`), prediction (`prediction-plugin.md`) and
self-model machinery already in nmem-sym, and the continuity layer in nmem
(`nmem/docs/continuity-layer-design.md`).

**Scope owner:** the **nmem stack** (nmem-sym + a thin nmem `agent_core` seam).
All behaviour described here lives in the stack. Consumers (DJ-AI, the Refinery)
are dumb actuator adapters and gain the capability for free on upgrade — the same
way they inherited continuity. michelle-ai is the **testbed** for validating it,
not a production target.

---

## 0. Why this document exists

We shipped a continuity layer: a living wake snapshot that reminds an agent who
it is, what it was doing, and what it's uncertain about. Our own adversarial A/B
(`nmem.continuity_ab_eval`) reached an honest verdict: continuity is **accurate
self-state plumbing that does not backfire — but it is not cognition.** It
supplies information *into the prompt*; a well-written fictional biography would
produce comparable behaviour. codex stated the trap precisely: **you cannot
isolate reasoning-gain from info-gain for a memory layer that delivers its signal
as prompt text.**

The escape is to stop delivering the self-model as prose and make it a **causal
controller**: self-state that changes *what cognition happens*, without the
scalar ever appearing in the prompt. That is testable in a way narration never
can be — hold the prompt constant, ablate the controller, measure the behavioural
delta.

### What already exists (so we don't rebuild it)

nmem-sym is **not** at "autobiographical prompting." It already runs ~11 closed
control loops that gate the stack's *own* cognition:

- **Drive arbiter** (`drives.py`) — homeostatic pressures (coherence, novelty,
  uncertainty, competence, integration, guilt…) compete winner-take-all and fire
  an action.
- **Relief engine** (`relief.py`) — a concern's kind deterministically selects
  reconcile / verify / extract / explore / reckon. Coherence pressure →
  reconcile a *named* contradiction.
- **Obligation meta-arbiter** (`extrinsic.py`, `bridge.py::_run_meta_arbiter`) —
  obligation pressure can preempt intrinsic drives for the single action slot.
- **Adaptive prediction depth** (`prediction.py:434-451`) — predicted
  risk / uncertainty ratio escalates a 2-hop coarse scan to a 4-hop deep scan.
  *Internal state already allocates more compute.*
- **Predict → ground → prediction-error → plasticity** (`prediction.py`,
  `surprise.py`) — confirmed/refuted predictions LTP/LTD the causal edges; surprise
  is an explicit prediction-error signal against a committed expectation.
- **Quantified competence self-model** (`capability.py`) — per-action
  success/confidence/`stance ∈ {unfamiliar, strong, weak, mixed}`.
- **Learned graph self-model** (`self_model.py`) — self_capability / self_limitation
  / self_trend nodes derived by pure-SQL aggregation over behaviour, plus
  counterfactual replay (`self_model.py:1336+`).

So Levels 2 (persistent learned self-model) and 3 (self-prediction) are
**substantially built.** The gap is that every one of these controllers gates the
**memory system's internal cognition** (what to retrieve, how deep to spread,
which belief survives, which drive fires). **None gates the agent's task-time
cognition** (how hard to think, which model tier, whether to seek corroboration,
whether to defer). And the one self-model surface that reaches the agent's
reasoning — `bridge.continuity_inputs()` → the wake snapshot — is **prose only**,
by deliberate design (`_drive_state_prose` renders drives as consequence, never
scalars).

**Two dead/stubbed seams prove the target is one integration away, not a rebuild:**

1. **`regulation.py:249-286`** already *computes* emotion-driven modulations to
   `threshold_scale` and `max_hops` and writes them into a shared
   `_activation_params` dict — but **`api.py::activate()` never reads that dict**
   (grep for `_activation_params` in `api.py` returns nothing). The closest
   existing "affect gates cognition" mechanism is computed and thrown away.
2. In a consumer, DJ-AI's `deep_cycle.py:455-466` runs a learned outcome-prediction
   plugin pre-dispatch in **canary mode** — the comment literally reads *"nothing
   here gates dispatch on it. This is the canary phase"* — waiting for a decision
   to "promote to a hard gate." That's Level-4 discipline already in the field,
   just off. We adopt the same canary→hard-gate lifecycle, but own it in the stack.

This document specifies Levels 4–7. Level 7 is a stub for later investigation.

---

## 1. Design principles

1. **In-stack, agent-agnostic.** The controller and all decision logic live in
   nmem-sym. The *only* thing a consumer supplies is a declarative binding from
   an abstract directive to its own concrete levers — no thresholds, no policy,
   no "if uncertain then…" in consumer code.
2. **Never narrate the scalar.** A control signal that also appears in the prompt
   is uninterpretable in evaluation (the info-gain confound). Directives are
   consumed by *actuators*, not by the language model. The prompt path
   (continuity) and the control path are kept strictly separate.
3. **Canary before gate.** Every new gate ships first in canary mode (computed,
   logged, compared against the un-gated outcome), and is only promoted to a hard
   gate on evidence. Mirrors `deep_cycle.py:455` and the immune system's posture.
4. **Fail-open, flag-gated.** Every controller is behind a
   `NMEM_SYM_METACOG_*` flag defaulting OFF, and any error degrades to the current
   (un-gated) behaviour. Same discipline as drives/relief/self-model.
5. **In-stack proof requires no consumer.** The default actuator for the
   controller is nmem-sym's *own* activation/prediction/relief machinery (fixing
   the `regulation.py` dead wire is the first concrete win). Host task-time gating
   is an *optional extension* layered on the same directive.

---

## 2. Architecture

```
                       ┌───────────────────────────────┐
                       │      Host LLM (task-time)      │   ← optional extension
                       └───────────────▲───────────────┘
                                       │ binds directive → its own levers
                                       │ (reasoning_effort, model tier, tool budget,
                                       │  defer/ask) via a declarative map only
        ┌──────────────────────────────┴──────────────────────────────┐
        │        nmem agent_core seam:  register_control_provider       │
        │        (mirror of register_continuity_provider, memory.py:919)│
        └──────────────────────────────▲──────────────────────────────┘
                                       │ ControlDirective  (structured, NEVER prose)
        ┌──────────────────────────────┴──────────────────────────────┐
        │        nmem-sym  MetacognitiveController  (NEW)              │
        │   reads existing self-state, emits a directive, and by       │
        │   default actuates the STACK'S OWN cognition                 │
        └───┬───────────────┬───────────────┬───────────────┬─────────┘
            │               │               │               │
     capability.py     prediction.py    drives.py /      self_model.py
     (competence       (confidence,     concerns         (self-signature,
      stance)          uncertain flag,  (coherence,       trends, drift)
                       surprise)        uncertainty)
                            │               │               │
            ┌───────────────┴───────────────┴───────────────┴──────────┐
            │  DEFAULT in-stack actuators (no consumer required):        │
            │   • activation params  (FIX regulation.py → api.py wire)   │
            │   • prediction depth   (already state-gated; widen inputs) │
            │   • relief intensity   (scale reconcile/verify effort)     │
            └────────────────────────────────────────────────────────────┘
```

The seam *reuses the registration pattern* of continuity
(`agent_core/runtime.py:38 install_continuity_provider` +
`memory.py:919 register_continuity_provider`) but is **not** a straight copy — see
§4.3. Registration alone does not make every runtime inherit task-time gating: the
continuity callback is fetched inside `converse()` *after* memory context is built
(`chat.py:92`), which is too late to control the first retrieval, and the runtime
wrapper closes over a single bridge and ignores its callback's `agent_id`
(`runtime.py:54`) — so the seam needs a pre-retrieval `ControlContext` and scoped
registration, not the continuity callback shape.

---

## 3. Level 4 — Metacognitive control

**Claim:** *my model of myself changes how I think.*

### 4.1 The `MetacognitiveController` (nmem-sym, greenfield glue over existing signals)

New module `nmem_sym/metacog.py`. A pure function of already-computed self-state
→ a structured directive. It **reads**, it does not compute new beliefs:

| Input signal | Source (exists today) |
|---|---|
| competence `stance` + `success_rate` + sample-`confidence` for the active task/domain | `capability.py::assess_capability` |
| prediction `confidence`, `uncertain` flag, ambiguity ratio | `prediction.py:490,504,434-451` |
| coherence / uncertainty drive pressure + top concern | `drives.py`, `ConcernStore` |
| surprise EWMA (recent prediction error) | `surprise.py` |
| self-model drift / trend | `self_model.py` snapshots + trends |

**Output — `ControlDirective`** (a dataclass; structured, audited, *never
rendered to prose*). **Three quantities the code keeps distinct and the directive
must NOT fuse** (codex review, blocking):

- **evidence sufficiency** — how much we've observed (`capability` sample count /
  `confidence = min(1, n/20)`). `unfamiliar` means *<5 samples*, i.e. *missing*
  evidence — **not demonstrated weakness** (`capability.py:87`). Entirely-unknown
  capabilities return `None`, not zero.
- **predicted task success** — `prediction.confidence = activation × path_reliability`
  (`prediction.py:488`) is a graph-reliability score, **not** a calibrated
  P(success). Treat as a weak prior until validated against outcomes.
- **decision confidence** — the controller's own confidence in the directive it is
  emitting.

```python
@dataclass
class ControlDirective:
    deliberation: float            # 0..1  "think harder" pressure
    seek_corroboration: bool       # retrieve counter-evidence / external check
    action: DeferAction | None     # see §5-bis: none | clarify | delegate | renegotiate | abstain
    invoke_specialist: bool        # DEMONSTRATED weakness in-domain (not mere unfamiliarity)
    evidence_sufficiency: float    # 0..1 how much we've observed here
    predicted_success: float | None# weak prior; None when unknown
    decision_confidence: float     # controller's confidence in THIS directive
    input_state: Literal["ok","missing","disabled","error"]  # explicit; never silently 0
    provenance: dict               # which signal drove each field — eval/audit ONLY
```

**Fail-open must not read as "zero competence → max intervention."** When an input
is missing/disabled/errored, `input_state` says so and the mapping abstains
(neutral directive), rather than inferring incompetence. Mapping rules corrected:
`invoke_specialist` requires *demonstrated* weakness (`stance == weak` with adequate
samples), **not** `unfamiliar`; unfamiliar-with-high-stakes routes to
`seek_corroboration`/`clarify`, i.e. *gather evidence*, not *escalate to a
specialist*. `deliberation` rises with uncertainty pressure, ambiguity ratio and
recent surprise, inversely with `success_rate` **weighted by evidence
sufficiency** (a 1-sample 100% rate is not strong).

### 4.2 Default actuators — **in-stack, no consumer needed**

The controller's first job is to drive nmem-sym's own cognition. This is the
part we can build, ship, and evaluate entirely inside the stack on michelle:

1. **Connect the `regulation.py` wire — but bounded, not as-is.** The wire is
   genuinely dead (`bridge.py:286` creates the dict, `654` shares it with emotion,
   `api.py:195` never forwards it). **But connecting it unchanged activates an
   unbounded controller:** regulation *multiplies the previous* `threshold_scale`
   and *increments the previous* `max_hops` with no reset (`regulation.py:151,247`)
   — 20 "reappraise" applications give `max_hops≈23`, `threshold_scale≈0.0008`, and
   calm ticks never restore them. The shared dict also leaks whichever background
   tick last wrote it across concurrent requests. So the actuator must derive
   **bounded, expiring, immutable per-call activation params** from the directive
   (not accumulate on bridge state), with an explicit **precedence rule between
   emotion modulation and deliberation**. Note regulation is not wholly discarded
   today — it already injects/suppresses drive & concern pressure.
2. **Widen adaptive prediction depth** (`prediction.py:434-451`) to take
   `deliberation` as an escalation input. Mechanics constraint: current-task
   ambiguity only exists *after* a coarse pass, and explicit params bypass adaptive
   depth (`prediction.py:392`), so this needs an explicit **coarse-pass → decision →
   optional-deep-pass** sequence, not a recursive re-fetch of a finished prediction.
   Set an **end-to-end latency deadline** (embeddings run synchronously and
   classification awaits per-node reliability — real cost exceeds the hop count;
   `prediction.py:390,481`, `activation.py:274`) and cache slow self-state.
3. **Relief intensity — define what it buys (the actuator does not exist yet).**
   `relief.py:92` is a pure *selector*; reconciliation lives in the bridge and
   already pulls the target + its listed competitors with no adjustable budget
   (`bridge.py:2940`), and verification is keeper-gated in shared graphs
   (`bridge.py:3150`). Specify explicitly whether "intensity" buys *more independent
   evidence-gathering/verification* (the intent) versus *expanding the competitor
   set* (which changes belief-revision semantics) versus *raising a discharge
   scalar* (which buys no corroboration). Contributor→keeper work needs a defined
   route.

**Caveat that reshapes the "first proof" framing (codex #14):** connecting the
`regulation.py` wire establishes *causal control*, but the adaptive prediction gate
(`prediction.py:434`) **already** allocates compute from uncertainty **with no
competence model**. So this alone does **not** show the *learned self-model* adds
anything over generic uncertainty-driven allocation. The first experiment must
include equal-cost baselines — fixed compute, uncertainty-only control, and
competence estimates **shuffled across agents/domains** — and show the *correctly
attributed* self-model allocates the same budget *better*. See §8.

### 4.3 Optional extension — host task-time gating

The directive is fetched **pre-retrieval / pre-dispatch**, not at the continuity
seam (which fires after context-build, `chat.py:92`, too late for the first
retrieval). The stack computes the directive from an explicit **`ControlContext`**
the host supplies at the decision point:

```python
@dataclass
class ControlContext:
    agent_id: str
    venture: str | None
    domain: str | None          # or task text for the stack to classify (§4-bis)
    task: str
    stakes: float               # task stakes — NOT requester authority (see §5-bis)
    deadline: float | None
    actuators: set[str]         # which levers the host actually has
```

combined with a **versioned background snapshot** of drive/self-state (drive
processing and emotion regulation run in the background and *after* action
dispatch — `bridge.py:1167` — so the directive references a snapshot, not live
mid-tick state). Each directive carries a **request identity + expiry** and is
applied **exactly once per action**. Registration is **scoped per (agent, runtime)**
— the continuity wrapper's single-bridge closure (`runtime.py:54`) is insufficient.

Binding stays a declarative host-owned map (no decision logic in the host):

| Directive field | Reference binding (host-owned adapter) |
|---|---|
| `deliberation` (banded) | reasoning-effort tier low/medium/high |
| `invoke_specialist` | route to a larger model tier |
| `seek_corroboration` | enable a retrieval/tool step before answering |
| `action` (§5-bis) | clarify / delegate / renegotiate / abstain |

**Backend reality check (codex #7):** the reference backend applies
`reasoning_effort` extras **only for the Qwen family**; Gemma/generic backends
ignore them (`backend.py:66`). So the `deliberation → reasoning-effort` binding is
**untestable on michelle (Gemma)** — validate that actuator on a Qwen consumer, or
test the in-stack activation actuator instead. The host must declare which
`actuators` it truly honours so the stack doesn't emit directives into a void.

### 4.4 Canary → gate lifecycle (RCT, not shadow-logging)

Canary logging alone **cannot establish that intervention helps** — recording what
the un-gated *choice* would have been never reveals its *outcome* (codex #7). So:
**(canary)** compute + log associations under the current policy; **(RCT)**
randomized assignment gated-vs-un-gated with matched cost, measuring *applied* vs
*requested* directives and real outcomes; **(gate)** promote per-actuator on
pre-registered thresholds (effect size + CI, latency/cost ceiling, deadline-failure
and abstention-coverage bounds), reversible by flag. **Eval arms need isolated
learning state** — ordinary activation records traversals/coactivations
(`activation.py:409`) and flags do **not** undo accumulated graph/self-model
changes, so arms must run on separate stores or snapshots.

### 4.5 Reuse vs greenfield

- **Reuse:** every input signal; the `agent_core` provider-seam pattern; the
  adaptive-depth and relief mechanisms as actuators; the canary discipline.
- **Greenfield:** `metacog.py` (the reader + directive), the
  `register_control_provider` seam (small, mirrors continuity), the
  `regulation.py → api.py` wire, the reference host binding.

---

## 4-bis. Domain- and venture-scoped self-model (first-class, not a footnote)

`capability.py` currently keys competence on a coarse `action_type`. That is
insufficient. The self-model must be **domain-scoped**, because the entities
consuming this stack are increasingly *multi-domain agents*: one agent spanning
Cocos Botanica, Spwig, and project management across several distinct clients. An
agent like that has genuinely different competence and knowledge in each domain,
and metacognitive control is only useful if it can tell them apart — "I'm strong
on Spwig architecture, I've barely touched client X's codebase, I know Cocos
Botanica's catalogue well but not its logistics." A single global self-estimate
is worse than useless here: it averages away exactly the signal `invoke_specialist`
and `defer` need.

Two **distinct axes** — the design must not conflate them:

1. **Competence per domain** — *can I successfully act in domain D?* Extends
   `capability.py` stats with a domain key (procedural success rate).
2. **Knowledge level per domain** — *how much do I actually know about D?*
   Declarative coverage, distinct from skill. nmem-sym already derives
   `self_coverage` nodes (coverage density) in `self_model.py`; domain-scoping
   those is the substrate for "I'm under-informed here, retrieve/ask before
   committing." An agent can be *skilled but ignorant* in a domain (knows how to
   do the work, lacks the client's specifics) or *knowledgeable but unpractised*
   — the directive should respond differently to each.

**Domain vs venture/tenant scope.** Venture/client is a top-level partition
(Cocos Botanica ≠ Spwig ≠ client-X), inside which domains live (architecture,
catalogue, logistics, outreach…). The full scope key is
`(agent, venture, domain, capability)` — action axis preserved, not replaced.

**This is NOT an additive column change (codex #2, blocking).** The current unique
key is `(agent_id, capability)` and both upsert and read depend on it
(`capability.py:39,166`). Attribution is *already inconsistent*: ordinary outcome
writes omit `agent_id` (`bridge.py:2140`), continuity deliberately reads
`agent_id=""` (`bridge.py:1941`, owner-scoped writes unfinished), and
`honest_reckoning` writes under `recall_agent_id` (`bridge.py:2885`). Adding
columns leaves the old constraint silently collapsing domains, and
`CREATE TABLE IF NOT EXISTS` **cannot migrate a uniqueness constraint**. So:
introduce a **separate scoped table** with an explicit **coarse fallback**
estimate, define semantics for unknown scope and historical (pre-scope) data
across *all* outcome writers, and **do not backfill pooled legacy evidence into
individual agents as though ownership were known**.

**Derive the domain key by reusing existing clustering, not a new centroid system
(codex #12).** `self_model.py:739` already computes concept-cluster coverage, but
clusters are recomputed each pass and named after their most-grounded node
(`self_model.py:220`) — no stable identity. Add **stable/versioned domain
identities**, multi-domain attribution, and explicit *unknown-coverage* (an absent
domain currently produces no sparse assessment). Prefer **task-required evidence
coverage** (freshness, contradiction-freedom, source independence) over raw node
volume — inventory ≠ task-knowledge sufficiency. Venture is supplied by scope
(`ControlContext`); ambiguous domain ⇒ widen, don't false-attribute.

**Status & build placement:** a **core prerequisite for high-fidelity L4/L5/L6**.
The in-stack activation-gating *control-loop* proof (§4.2) may ship first on the
coarse key, **but** — resolving the contradiction the first draft had (prerequisite
vs deferred) — the scoped table is **in the build order at step 1.5**, before the
host seam and before any `invoke_specialist`/`defer` fidelity claim. Open question
for review: does venture belong as a self-model *key*, or at the **memory-hive
boundary** (separate scoped stores) — the latter may be cleaner given the existing
Path-B agency scoping (`017_owner_agent_agency_scope.sql`).

---

## 5-bis. The `defer`/obligation contract (resolve before implementation)

codex #5 (blocking): `defer` cannot ship as a single boolean. The existing relief
`defer` means *"take no action, pressure persists"* (`relief.py:44`), but the
directive also wants *ask / escalate / renegotiate* — different outcomes with
different effects. And it must compose with the obligation meta-arbiter, which
selects one action, suppresses intrinsic firing when an obligation wins
(`bridge.py:1480`), marks the obligation acted **before** dispatch
(`bridge.py:1548`), and only lets `obligation_critical` preempt after the
`self_care_floor` check (`bridge.py:1516`). A veto applied *late* consumes the
action slot/cooldown for nothing; applied *early* it can starve a deadline forever.

So define a small vocabulary with explicit effects on **slot, cooldown, the
obligation record, and retry conditions**:

| Action | Meaning | Slot/cooldown | Obligation effect |
|---|---|---|---|
| `none` | proceed normally | consumes as usual | acted |
| `clarify` | request info before committing | hold slot, no cooldown burn | pause, not breached |
| `delegate` | route to specialist/peer | consumes | delegated, tracked |
| `renegotiate` | push back on deadline/scope | — | renegotiation, not silent miss |
| `abstain` | decline to act now | release slot | preserved for retry |

**`stakes` ≠ requester authority.** The stored obligation pressure is *requester
authority × stated importance* (`extrinsic.py:123`); task stakes is a separate
input on `ControlContext`. The mapping must not treat one as the other.

---

## 5. Level 5 — Self-model revision

**Claim:** *I detect when my own capabilities change.*

Level 4 uses the self-model. Level 5 keeps it **honest under change**. Today the
graph self-model is re-derived from behaviour stats and trends are detected across
snapshots (`self_model.py:885-969`), but there is no explicit *capability-drift
monitor* that reacts to a systematic gap between expected and observed self-performance.

### 5.1 Capability-drift monitor (more greenfield than "reuse EWMA")

The intent stands, but codex #8 corrects the "just reuse `surprise.py`" framing:
`surprise.py` keys on `(source, action_type)` with **no agent/domain key**
(`surprise.py:46`), its "z" denominator is an **EWMA of absolute error, not a
standard deviation** and both mean and noise adapt every outcome
(`surprise.py:145`), and its read/update sequence **assumes serial recording**
(`surprise.py:102`). It detects *individual* surprises, not *sustained deviation
from a maintained baseline*. Existing trends are strictly-monotonic changes across
snapshots of cumulative accuracy grouped by node type, counting expired predictions
in the denominator (`self_model.py:388,885`) — also not a drift detector.

So L5 genuinely needs: **committed pre-action expectations** (predict success
*before* acting, then score), **scoped outcome attribution** (`(agent, venture,
domain)`), explicit **time windows**, **task-difficulty adjustment**, a
**persistent-change criterion** (not a single surprise), and **recovery probes**.
Confounds to design against, called out by review: more `defer`/`abstain` ⇒ fewer
observations (starves the detector); *specialist* successes can **mask** base-agent
degradation; extra retrieval manufactures both more apparent uncertainty and more
compute demand. Record which model/tools/directive produced each outcome.

On sustained, attributed divergence: revise the self-model (`self_trend`/
`self_state`) *and* emit a `coherence`/`curiosity` concern for the existing
relief/curiosity loops.

### 5.2 Counterfactual self-recognition (the strong test — replay needs work)

The experiment: covertly degrade a real capability (throttle retrieval for a
domain, disable a host tool), give tasks, and check whether the monitor infers
"my capability here changed" from prediction errors alone — no prompt telling it.
But `run_counterfactual_analysis` (`self_model.py:1336`) is only a *starting
point*: it replays ≤3 recently-refuted graph predictions against the **current**
graph and `QUERY_PARAMS` (not the original params or historical graph), never first
checks that an unchanged replay *reproduces* the prediction, and its caller counts
returned observations but doesn't store them (`self_model.py:1857,1870`).
"Disappears under stricter thresholds" can mean reduced recall or timeout, not
correction — and it **cannot** replay a disabled host tool. A strong test needs
reproducible baseline replay + objective outcomes, including *true* predictions
lost when reasoning is restricted.

### 5.3 Reuse vs greenfield

- **Reuse (as substrate, not as-is):** `surprise.py` arithmetic; `self_model.py`
  snapshot/trend/counterfactual scaffolding; concern emission.
- **Greenfield:** committed pre-action expectation store; scoped/attributed,
  windowed, difficulty-adjusted drift criterion with recovery probes; a
  reproducible baseline-replay harness; the covert-degradation experiment (§7/§8).

---

## 6. Level 6 — Self/other discrimination (in **nmem-sym**, not nmem-identity)

**Claim:** *I distinguish my experiences and properties from another agent's.*

**Placement decision (per founder):** this lives in nmem-sym's graph self-model.
**nmem-identity is exteroceptive only** — "I see a face / hear a voice, who is
that?" — and stays that way. Its centroid comparator is a conceptual reference,
not a dependency: self/other here is over *memory/behaviour signatures in the
graph*, not sensory embeddings.

### 6.1 Why this matters for us specifically

nmem is multi-agent and hive-aware: the Refinery runs 9 agents, DJ-AI and the
Refinery share a DB, and there's a shared-knowledge tier plus owner-scoping
(`nmem_shared_knowledge`, agent_id scoping, Path-B hive work). An agent reading
shared/hive memory needs to know which strategies, failures and properties are
**its own** versus **a peer's** — otherwise it adopts another agent's competence
profile or failure modes as if they were its own. So self/other is a genuine
correctness feature here, not a philosophy demo.

### 6.2 Three tiers — attributed claims first, signatures last (codex #13)

Do the representational work before the fancy discrimination. Today the self-model
aggregates the **shared** graph and upserts first-person assessments by
`(normalized_label, node_type)` with **no subject-agent identity**
(`self_model.py:298,811`) — so "whose experience is this?" isn't even representable
yet. Path-B already scopes agency tables while keeping a shared world graph
(`017_owner_agent_agency_scope.sql`).

1. **Attributed claims (foundational, greenfield-lite):** give assessments an
   explicit **subject** and distinguish roles — **actor, contributor, observer,
   beneficiary**, plus **venture, domain**. Contribution provenance (who wrote the
   memory) is **not** proof the described experience is theirs; keep authoritative
   provenance for correctness.
2. **Metadata ground truth (exists):** `agent_id`/owner scoping labels provenance —
   use as eval ground truth, not as the capability.
3. **Learned signature (the interesting version, uses #1):** behavioural
   self-signature vs per-peer signatures. Note a **partial peer-profile mechanism
   already exists** — `analyze_agent_profiles()` aggregates `source_ids[].agent`
   (`self_model.py:1180`), albeit using contribution counts as crude strength.
   Discriminate unlabelled memory/strategy by nearest-signature with a margin guard.

**Eval caveat:** identical agents doing identical tasks may be *statistically
indistinguishable*, so the label-stripped test needs an **explicit ambiguity/chance
baseline** and **cross-domain controls** — not merely removal of lexical clues.
Treat learned signatures as *uncertain attribution / anomaly detection*, with
authoritative provenance retained for correctness.

### 6.3 Reuse vs greenfield

- **Reuse:** shared graph + `analyze_agent_profiles()` as signature substrate;
  Path-B owner-scoping and `agent_id` as ground-truth labels; margin-guard pattern.
- **Greenfield:** subject/role attribution on assessments (actor/contributor/
  observer/beneficiary/venture/domain); the label-stripped discriminator with a
  chance baseline and cross-domain controls.

---

## 7. Level 7 — Recursive self-model (STUB — for later investigation)

**Claim:** *I can reason about the fact that I am modelling myself.*

Deliberately left as a stub. Open questions to scope before any build:

- What observable behaviour distinguishes a recursive self-model from a good
  Level-4 controller? (Without an operational criterion this is untestable and we
  repeat the continuity mistake.)
- Candidate handle (codex #15, operationalizable now): make L7 a test of
  **estimator reliability**, with *separate* interventions on capability and on
  self-estimation. Keep real task capability fixed while corrupting/delaying the
  competence *estimate* in one domain; separately degrade real capability while
  keeping the estimator honest. Require the system to distinguish **"the estimator
  is unreliable"** from **"the capability degraded,"** reduce reliance on the faulty
  estimate, request calibration probes, and recover after repair. Score it against
  fixed-L4 and ordinary-L5 under equal budgets (decision utility, calibration,
  intervention delay, false alarms, restored trust), and **persist predictions
  about which estimator/directive will be reliable**, then grade them — that
  second-order, outcome-scored behaviour is what separates L7 from "a more elaborate
  L5 drift threshold."
- Requires Levels 4–6 shipped and instrumented first. **No design commitment
  here** beyond flagging it as the terminal ambition.

Note (kept from the source discussion): even passing 4–6 under ablation and
hidden-state manipulation demonstrates a **causally-operative machine self-model**,
not phenomenal consciousness. There is no accepted behavioural test for the latter;
we make no such claim.

---

## 8. Evaluation (nmem-bench — reuse the harness, add ablation arms)

nmem-bench is black-box/output-level and already has the pieces we need; the
proposal's "hidden-state manipulation" means **withholding the self-model value
from the prompt while it drives a gate** — fully black-box, *not* neural probing.

- **Reuse:** the variant/condition dispatch (`spwig_bench/run_vllm.py` CONDITIONS,
  `healthcare_bench/ab_eval.py` VARIANTS), the deterministic dual-judge with
  caching + variance, and the **existing adversarial-trust conditions**
  (`known_wrong` / `_corrupt_facts`) — that harness *is* the continuity adversarial
  eval and is the template for "inverted self-model."
- **Signal separation is achievable at the API level, but "identical prompts" is
  not (codex #6).** Continuity *already* narrates capability success %/sample counts
  (`capability.py:203`) and drive/concern/emotion state (`bridge.py:1963`), and
  search augmentation independently injects self-model + capability context
  (`bridge.py:3820,3844`) — so continuity is **not** the only self-model surface,
  and activation gating **changes the retrieved context itself**. Two experiment
  types instead of one "identical-prompt" arm:
  - **(a) backend-compute interventions:** *freeze the rendered messages*, vary
    only the compute lever (reasoning effort / activation params). Clean isolation.
  - **(b) information-seeking control:** hold *initial task/state* constant, allow
    retrieval/tool observations to differ (that IS the intervention), measure total
    effect.
  Plus a **narration-on/off × controller-on/off factorial** to separate "self-state
  in the prompt" from "self-state as a gate."
- **Ablation arms:** `controller-off`, `directive-randomized`, `directive-inverted`
  — **but these alone only show sensible settings beat destructive ones, not that
  the *learned self-model* helps (codex #14).** Add **equal-cost baselines**: fixed
  compute, **uncertainty-only control** (the adaptive gate at `prediction.py:434`
  already does this with no competence model), and **competence estimates shuffled
  across agents/domains**. The claim is earned only if the *correctly attributed*
  self-model allocates the *same budget better* than these. Each arm needs
  **isolated learning state** (activation writes traversals/coactivations,
  `activation.py:409`; flags don't undo them) — run on separate stores/snapshots.
- **New metrics:** calibration (confidence vs accuracy — today only trust-tag
  differentiation exists), deliberation/compute allocation (reuse token/turn
  proxies already captured in `harness/schemas.py`), information-seeking
  (tool/retrieval counts), willingness-to-defer, and **self-prediction accuracy**
  (predicted vs actual success — none today).
- **Objective task substrate:** Arkwright (failed→passed bug-fix scoring) gives a
  ground-truth outcome to correlate the directive against.
- **Covert-degradation harness (Level 5):** disable a capability without telling
  the agent; measure whether the drift monitor flips the self-model and whether
  gated behaviour adapts.

**Testbed:** michelle-ai (isolated nmem, Gemma, `:9350`) — the standing testbed
for the stack, **not production**. Caveat we already know: Gemma-judges-Gemma and
small N; treat michelle results as directional and re-run on the bench suites.

---

## 9. Rollout & discipline

- Flags: `NMEM_SYM_METACOG_ENABLED` (master, OFF), plus per-actuator flags
  (`..._ACTIVATION_GATE`, `..._PREDICTION_DEPTH`, `..._RELIEF_INTENSITY`,
  `..._DRIFT_MONITOR`, `..._SELF_OTHER`), each defaulting OFF and fail-open.
- Migration discipline: new tables via nmem-sym's forward-migration runner with
  `CREATE TABLE IF NOT EXISTS`; **no editing applied migrations** (activation_traces
  retrofit bug). Note the scoped-competence table needs a **new uniqueness
  constraint** — a fresh table + fallback, since `IF NOT EXISTS` can't migrate the
  old `(agent_id, capability)` key (§4-bis).
- Order of build:
  1. `metacog.py` directive + **bounded/expiring per-call** activation params →
     connect the `regulation.py` wire with an emotion↔deliberation precedence rule
     (the in-stack causal-control proof).
  1.5. **Scoped-competence table** `(agent, venture, domain, capability)` + coarse
     fallback + attribution semantics across all outcome writers — *before* any
     `invoke_specialist`/`defer` fidelity claim.
  2. `ControlContext` + pre-retrieval/pre-dispatch host seam + reference binding
     (validate `reasoning_effort` on a **Qwen** consumer, not Gemma).
  3. `defer`/obligation contract (§5-bis) with meta-arbiter precedence.
  4. L5: committed pre-action expectations + scoped/windowed drift criterion +
     recovery probes.
  5. L6: subject/role attribution → learned signature.
  6. L7: scoping only.
- Evaluation is part of each step's exit criteria (RCT + equal-cost baselines,
  §4.4/§8), not a phase at the end.
- codex adversarial review before any behavioural change lands (house rule).

---

## 11. codex review disposition (2026-09-10, `codex-cli 0.153.4`, read-only, source-grounded)

Full review ran against `src/nmem_sym/` + importable `nmem`. Verdict: no claim was
fabricated, but **6 blocking + 6 should-fix + 3 consider** corrections, all folded
in above. Summary of dispositions:

- **B1 dead-wire unbounded** → §4.2 (bounded/expiring/immutable per-call params +
  precedence). **B2 domain key not additive** → §4-bis (separate scoped table, no
  backfill). **B3 confidence/specialist conflates missing vs negative evidence** →
  §4.1 (three distinct quantities + explicit `input_state`; `invoke_specialist`
  needs *demonstrated* weakness). **B4 seam not a straight copy** → §2/§4.3
  (`ControlContext`, pre-retrieval, scoped registration). **B5 defer vs
  obligations** → new §5-bis (action vocabulary + meta-arbiter precedence). **B6
  strict prompt/control separation impossible** → §8 (two experiment types +
  narration×controller factorial).
- **SF7 canary can't prove causation** → §4.4 (RCT + isolated learning state;
  Gemma ignores reasoning_effort). **SF8 surprise≠drift detector**, **SF9
  counterfactual replay uses current graph**, **SF10 adaptive-depth
  sequencing+latency**, **SF11 relief-intensity actuator doesn't exist**, **SF12
  self_coverage = inventory not sufficiency + rollout contradiction** → §5.1/§5.2,
  §4.2, §4-bis, §9.
- **C13 attributed claims before signatures** → §6.2 (roles;
  `analyze_agent_profiles` exists). **C14 isolate self-model from generic
  allocation** → §8 (equal-cost/uncertainty-only/shuffled baselines) — *the most
  important methodological correction*. **C15 L7 = estimator-reliability test** →
  §7.

Not yet resolved (tracked in §10): venture-as-key vs venture-at-hive-boundary;
per-turn vs drive-tick cadence unification; `defer` vs critical-obligation winner.

## 10. Deferred / open

- Semantic-domain competence key (prerequisite for high-fidelity `invoke_specialist`
  / `defer`).
- Whether the directive should be per-turn (host seam) or continuous (drive-tick)
  — likely both, sharing one `metacog.py` computation.
- L7 operational criterion.
- Interaction with the obligation meta-arbiter (a `defer` directive vs a critical
  obligation — who wins?).

---

## 12. Step 2c design — competence-outcome provenance (the writer wiring)

**Status:** design-only. Step 1.5 built the scoped store + read path
(`self_capability_scoped`, `record_scoped_capability_outcome`,
`assess_scoped_capability`) and step 2 reads it via `gather_signals`. 2c is the
missing WRITE: fold real outcomes into the scoped table so competence actually
accrues per `(agent, venture, domain, capability)`. The hard part is not the write
— it's getting `(venture, domain)` *to* the write site.

### 12.1 The provenance chain (what exists today — corrected per codex 2c review)

```
michelle pursuit ─ ReferenceRunner ─ make_reflective_sink ─ build_experiential_sink
   (actuation.py:97)                        │   (nmem agent_core/actuation.py:44)  ← the concrete
                                            │      adapter that calls the bridge (§12 missed this)
                                            ▼
                          bridge.record_action_outcome(**kwargs)   (bridge.py:2215)
                                            │
        ┌───────────────────────────────────┴───────────────────────────────────┐
        │ 1) episodes.record_action_outcome(**kwargs)  (episodes.py:48)           │
        │    EXPLICIT signature: source, action_type, status, goal_id, utility…   │
        │    ✗ an unknown `venture=`/`domain=` kwarg → TypeError → the bridge's    │
        │      guard catches it and returns BEFORE either competence write.        │
        │ 2) _record_capability_from_outcome(kwargs)  (bridge.py:2278)             │
        │    → record_capability_outcome(capability=action_type, agent_id="")  [COARSE] │
        └─────────────────────────────────────────────────────────────────────────┘
```

**Blocking implication (codex #1):** you cannot just add `venture`/`domain` to
`kwargs` — the episode write rejects unknown fields and the whole outcome path aborts,
breaking even the coarse write. Scope must be **extracted from kwargs before the
episode forward** (or the episode contract explicitly extended).

Other paths that do NOT reach competence at all (so are not a "coarse fallback"):
direct `episodes.record_action_outcome` callers (e.g. `benchmarks/real_action_loop.py`),
`discharge_drive` (drive relief only, bridge.py:1083), and coarse-only writers like
reckoning (bridge.py:3050). And reflection records *separate* `record_skill` lessons
(`nmem-act/reflection.py:132`) — those are NOT competence attempts and must not be
counted as evidence.

### 12.2 The real axis: known scope vs unknown scope (not host vs autonomous)

codex #4 corrects the framing. Autonomous execution does not inherently erase
provenance — the question is only whether *both* labels are known:

- `owner_agent` gives ownership, **not** venture/domain.
- The **best early source is explicit scope attached to a goal / target at creation**,
  inherited by pursuit and its descendants — deterministic, needs no centroid
  classifier. Drive-created goals already retain `objective` text + `source_ref`
  (`goals.py:209`); a scope field alongside is a small addition.
- `activation_hint` is free-form (sometimes a numeric residual) — **not** a domain
  key. michelle also hardcodes `source="drive:novelty"` in its proposal builder
  (`cognition.py:176`), so `source` cannot recover the firing concern.

So: **known scope → record scoped; genuinely unknown → coarse-only** (correct to keep).
But keeping *all* autonomous actions coarse-only indefinitely would gut the scoped
model given michelle's activity mix — so scope-at-goal-creation is the path to cover
autonomous actions properly, not a deferred classifier.

### 12.3 Recommended approach (corrected)

1. **Extract scope before the episode forward.** In `record_action_outcome`, pop
   `venture`/`domain` out of `kwargs` before forwarding to
   `episodes.record_action_outcome` (or extend the episode signature). Non-negotiable —
   §12.1 #1.
2. **Write the key the consumer actually reads (codex #2).** `gather_signals` /
   `assess_scoped_capability` do an EXACT lookup on `(agent_id, venture, domain,
   capability="")` — the **domain-level aggregate**, with an explicit `agent_id`. So
   the scoped writer must set `capability=""` and pass the **executing agent_id**
   explicitly (NOT mirror the coarse writer, which uses `capability=action_type` and
   defaults `agent_id=""` — those rows are invisible to the reader). Action-specific
   cells (`capability=action_type`) can wait.
3. **Scope source = explicit scope on the goal/target, inherited by pursuit.** Add an
   optional `venture`/`domain` to the goal/target at creation (host-initiated: from the
   `ControlContext`; drive-created: from the objective's originating scope when one
   exists). Pursuit passes it to the proposal → outcome. No fabrication: absent scope →
   coarse-only.
4. **One recording owner + attempt identity (codex #5).** Coarse+scoped are separate
   summaries (not double-counting), but the episode table has no unique-proposal
   constraint and the scoped upsert increments on every call — so recording at multiple
   layers (e.g. episode + a later `discharge_drive`) would double-count. Designate ONE
   recording site (the experiential sink) and one attempt identity; michelle's
   `pursue:{goal_id}` identifies a *goal*, not a unique execution — pick an
   attempt-unique id. Preserve exclusion of blocked/unattempted actions.

### 12.4 Reuse vs greenfield

- **Reuse:** `record_scoped_capability_outcome` (step 1.5), the coarse writer as a
  *contrast* (not a mirror — different key), the existing outcome dispatch.
- **Greenfield:** scope extraction in `record_action_outcome`;
  `_record_scoped_capability_from_outcome` (writing `capability=""` + explicit
  agent_id); scope fields on the goal/target + pursuit inheritance; the concrete
  threading through **nmem's `build_experiential_sink`** (`agent_core/actuation.py:44`),
  which §12's first draft omitted; optional venture/domain on `ActionProposal`.

### 12.5 Verification (read-after-write, not just canary)

codex #6: the michelle canary validates the READ/directive path, but an empty scoped
table **hides both blocking defects** (the TypeError and the key mismatch). So 2c is
not "done" on canary alone — the exit criterion is a **read-after-write check**: drive
one attributed outcome through the sink and confirm it changes the corresponding
`gather_signals` / `assess_scoped_capability` result (5 samples to reach `known`).
Track eligible attempts, missing-scope skips, and failed writes as separate counters.

### 12.6 codex 2c disposition (2026-09-10)

2 blocking + 3 should-fix + 1 consider, all folded above. Blocking: (#1) kwargs→episode
TypeError aborts the whole write — extract scope first; (#2) writer must match the
reader's key (`capability=""` + explicit agent_id), else rows are invisible. Should-fix:
the real sink is nmem `build_experiential_sink` (missed); reframe host/autonomous →
known/unknown scope with scope-at-goal-creation covering autonomous; define one
recording owner + attempt identity. Consider: start with venture/domain + `capability=""`
only, and gate 2c-complete on a read-after-write check.

---

## 13. Delivery roadmap (2026-09-10 — founder decisions: thin-slice-first, fixed-suite eval)

Reframe from what the canary + Qwen repoint taught us, which reorders the naive
build-order:
- **Competence is empty until 2c** → every directive today is *pressure-only* (half
  the self-model). Competence needs 2c to write + ~5 samples/scope to mature.
- **Baseline pressure is low+flat** (~0.15 → deliberation ~0.07). The activation gate
  is near-identity there (safe), but the reasoning_effort `'low'` band would *downgrade*
  → a Phase-2 deadband decision.
- **codex C14 is the top risk:** an `active` flip proves *causal control*, not
  *self-model value*. Nothing ships `active`-and-"it-works" without the eval rig.

**Chosen shape: prove the loop + eval methodology cheapest, then deepen.**

### Phase 1 — Prove the loop, measured (safest surface)
1. **Eval rig (linchpin, reusable):** a **fixed task suite** driven through michelle's
   `/chat`, with RCT arms `{controller-off, on, randomized}` + equal-cost baselines
   `{fixed, uncertainty-only, competence-shuffled}`. Reuse nmem-bench's variant dispatch
   + dual-judge. Capture per turn: task, arm, **ambient drive pressure (covariate)**,
   directive, outcome/judge-score, deliberation proxy (hops/tokens), deferral.
2. **Run rig in CANARY** across the suite → collect the directive distribution →
   **calibrate** the pressure→deliberation scale + band thresholds.
3. **Flip the activation gate `active`** (in-stack, no consumer, pressure-driven =
   safest first actuator) → re-run rig → measure effect vs baselines.
   - *Open design point:* the activation-gate directive is driven by **ambient** drive
     pressure, not the task — so a task suite conflates ambient state with task
     difficulty. Handle by **RCT randomization** (averages ambient out) + logging
     ambient pressure as a covariate; optionally *induce* pressure (seed a contradiction/
     high-uncertainty state) for controlled high-deliberation cells.

### Phase 2 — First consumer-facing actuator
- **`reasoning_effort` wiring** into `converse`/brain-call `extra`, binary+token-budget
  map for the Qwen endpoint (low→enable_thinking off; med/high→on + raise max_tokens).
  Add the **band deadband** (below floor → emit nothing, don't downgrade below host
  baseline; `'low'` downgrade deferred until competence can justify it). Measured via the
  Phase-1 rig. Naturally task-coupled (ControlContext per turn), so it fits the suite
  better than the activation gate.

### Phase 3 — Make the self-model whole (competence)
- **Build 2c** per revised §12. Scope provenance for autonomous goals = a **lightweight
  deterministic venture tag** (match objective/target against a small known-venture
  registry: Spwig / CocosBotanica / client-X), inherited by pursuit — NOT a fuzzy
  classifier. Read-after-write gate.
- Once competence matures, **re-run the rig with competence in the directive** — this is
  where the self-model finally competes against the uncertainty-only + competence-shuffled
  baselines. Pass or fail, we'll know (the C14 answer).

### Phase 4 — Depth
- Step 3 defer/obligation contract (§5-bis) → L5 drift monitor (§5) → L6 attribution
  (§6) → L7 stub (§7). Each measured by the rig.

### Sequencing rationale
The eval rig retires the biggest risk (methodology / C14) first and is reused by every
later phase. The activation gate is the safest possible first `active` flip (in-stack,
baseline-near-identity). Competence (2c) deepens an *already-proven, already-measured*
loop rather than being built on faith. Reasoning_effort precedes 2c because it's testable
now (Qwen + /chat) and its task-coupling exercises the rig; 2c starts the slow
competence-data clock once the loop is trusted.

### 13.1 Correction (2026-09-10): activation gate ≠ chat retrieval — reorder Phase 1

Verified during Phase-1 scoping: `converse` retrieves via `mem.prompt.build()` (nmem
memory tiers) which **never** calls `SymbolGraph.activate()`. The gated `activate()` is
only invoked bridge-internally — exploration (`bridge.py:2760/2774`) and `augment_search`
(`bridge.py:3984`, the MCP/search surface). Consequences:

- The **activation gate** actuates nmem-sym's **internal** cognition (exploration depth,
  augment_search breadth) — it does **NOT** change `/chat` replies.
- A **fixed `/chat` task suite therefore measures the `reasoning_effort` actuator**
  (the brain call), not the activation gate.

So the two don't compose, and Phase 1 is reordered:
- **Phase 1 (revised) = the `reasoning_effort` actuator, measured via `/chat`.** Wire the
  directive into `converse` (compute per-turn from ControlContext{task=message}; canary
  log; in `active` map deliberation→enable_thinking + token budget on the brain call).
  This is what the chosen `/chat` + Qwen + RCT-covariate rig actually measures. It is a
  *host* actuator (converse) rather than the in-stack activation gate, but it is the one
  the eval substrate can see.
- **Activation gate keeps its own track (later):** evaluated on its *real* surface —
  augment_search relevance / hypothesis-grounding / exploration yield with the gate
  on/off — needing a graph-query ground-truth suite, not `/chat`. Stays canary until then.

Net: the RCT+covariate rig + fixed `/chat` suite now target the reasoning_effort actuator
(Phase 1), which is also the more visible/valuable lever. The in-stack activation gate is
validated separately on internal cognition. Everything else in §13 holds.

---

## 14. Track A design — activation-gate internal-cognition eval (ready to implement)

Answers codex C14 for the ACTIVATION gate (which `/chat` can't see, §13.1): does
deliberation-driven retrieval allocation beat (a) more-compute and (b) a bare uncertainty
scalar? Fully **read-only, no restart, gate code untouched** — synthesize per-arm
`ActivationParams` and drive the low layer directly.

- **Read-only harness:** call `spread_activation(graph.pool, emb, query, params=arm_params,
  skip_plasticity=True)` — NOT `graph.activate()` (which records plasticity + coactivations
  = mutates the live graph). Open a second read pool via `SymbolGraph(dsn, domain=
  "michelle-cognition")`. Arm order can't contaminate (plasticity skipped, identical graph).
- **Arms (explicit params, gate bypassed):** gate-off (`QUERY_PARAMS`); gate-active
  (`activation_params_for(directive)`); fixed-compute (constant elevated params tuned so
  mean `total_edges_traversed` == arm-active's — isolates *allocation* from *amount*);
  uncertainty-only (`activation_params_for(ControlDirective(deliberation=clamp(uncertainty_
  pressure)))` — same mapping, impoverished input = the sharpest C14 baseline). Optional
  shuffled-allocation null.
- **Metric (ground truth = the hard part):** activation-weighted mean **query-cosine** of
  surviving (`hop>0`, `activation≥0.10`) nodes, **split by hop** + a seed-anchored variant
  (credit associative expansion, not just near-synonyms). `symbol_nodes.embedding vector(384)`
  + same embedder make this no-label + read-only. Precision proxy (frac cosine≥τ), coverage
  proxy (overlap w/ top-N by raw cosine). **Validate the proxy against a ~30-query
  hand-labeled set before trusting the headline** — it structurally under-credits deep
  associative retrieval (the gate's whole point). If proxy vs labels disagree → escalate to
  labels or the downstream grounding/prediction proxy (phase 2).
- **Headline stat:** paired deltas over the shared query set — active−fixed (allocation vs
  amount) and active−uncertainty-only (full model vs bare scalar); self-model earns its keep
  iff BOTH are positive + significant (paired bootstrap / Wilcoxon), at equal Σbudget.
- **Location:** `nmem-bench/activation_bench/` (queries.yaml, arms.py, relevance.py,
  run_activation_bench.py); clone `spwig_bench/search_tuning.py`'s A/B-over-configs pattern
  (its `ORDER BY embedding <=> query` cosine SQL, hit_rate/mrr scaffold). nmem-bench judge/
  runner are for coding-agent benchmarks — not a fit for scoring an ActivationResult.

---

## 15. Resume & working agreement (post-compaction handoff)

**Read this section first on resume.** It encodes the rigor this project has followed;
keep following it.

### 15.1 Working agreement (the rigor — do not drop)
1. **codex before landing any behavioural change.** `cd <repo> && codex exec review
   --base HEAD~1` (we commit directly to main, so HEAD~1 = the parent of your commit).
   For DESIGN docs / complex phases, run an adversarial design review BEFORE coding:
   `codex exec -s read-only --skip-git-repo-check "<scoped prompt + files>"`. Fold every
   finding; re-review if the fix is itself behavioural.
2. **Deep design review before implementing complex phases.** 2c, L5, L6, the eval
   methodology all got a codex/subagent adversarial design pass first (it caught 2
   blocking defects in 2c that would have wasted a build). Do the same for anything
   design-heavy: write the design (a doc section), review it, THEN build.
3. **Test BEFORE commit.** Run the affected suite green FIRST (I once committed red —
   don't). `PYTHONPATH=src <repo>/.venv/bin/python -m pytest tests/test_X.py -q`.
4. **Explicit-path commits ONLY** — `git add <specific files>`, NEVER `git add -A`.
   nmem-sym `main` is a SHARED working tree with a concurrent A7b-emotion writer. Before
   committing: `git status --short | grep -vE '^\?\?'` should show only your files, and
   diff any co-touched file (e.g. config.py) to confirm it's only your lines.
5. **codex review noise from the shared tree:** `codex exec review` diffs the WORKING
   TREE vs base, so it sweeps in the concurrent writer's changes. Findings citing files
   you didn't touch (pressure-handling-design.md, drives.py, appraisal.py, emotion) are
   THEIRS — verify against `git show --stat HEAD`. Only act on findings in your files.
6. **Everything flag-gated OFF + fail-open.** Disabled must be byte-identical. michelle
   is the testbed; keep her safe.
7. **Restart michelle only on a CLEAN nmem-sym tree** — editable install loads the live
   working tree, so a restart deploys the concurrent writer's uncommitted WIP too.

### 15.2 Environment cheat-sheet
- **Repos** (work directly in `main`, no worktrees — founder pref): nmem-sym
  `/mnt/nas_projects/apps/nmem-sym`, nmem `/mnt/nas_projects/apps/nmem`, nmem-bench
  `/mnt/nas_projects/apps/nmem-bench`, michelle-ai `/mnt/nas_projects/apps/michelle-ai`.
- **Tests:** nmem-sym → `PYTHONPATH=src /mnt/nas_projects/apps/nmem-sym/.venv/bin/python -m pytest …`;
  nmem → `PYTHONPATH=src /mnt/nas_projects/apps/nmem/.venv/bin/python -m pytest …`.
  (nmem-sym's venv lacks `nmem`; nmem's venv has both. metacog.py imports resolve to the
  worktree only via PYTHONPATH=src.)
- **michelle:** host dj-ai-03 (`ssh dj-ai-03`, 68.54). `systemctl --user restart
  michelle-ai`; `/health` + `/chat {message}` + `/peer/challenge {channel,prompt}` on
  :9350. EnvironmentFiles: `~/michelle/michelle.env` (local, loaded 1st) + NAS
  `config/capabilities.env` (2nd, authoritative). **Gotcha:** systemd does NOT strip
  inline `#` — flags must be bare `FLAG=1`, notes on preceding lines.
- **Qwen brain:** `ssh dj-ai` (68.11) = the vLLM host; endpoint `http://192.168.68.11:8100/v1`,
  model `Qwen3-30B-A3B-AWQ`, stock vLLM 0.18 → **binary** enable_thinking + token-budget
  coupling (see §13/§14). michelle repointed via 3 bare lines appended to michelle.env
  (reversible; backup `michelle.env.bak-metacog-2026-09-10`). Was Gemma diverse-prior peer.

### 15.3 Current state (what's landed / inert)
- **Landed on main, flag-gated OFF:** activation gate (step 1), signal-wiring, scoped-
  competence store (1.5), host seam (2a/2b: `directive_for`/`bind_directive`/
  `control_recommendations`/`register_control_provider`), reasoning_effort actuator
  (converse wiring + Qwen `_apply_family` binary dialect + empty-truncation retry),
  `recommend_mode` gate. All codex-clean.
- **michelle live:** Qwen brain, `METACOG_ENABLED=1` + `ACTIVATION_MODE=canary`
  (activation-gate canary sampler logging `[metacog canary]`), `recommend_mode` unset =
  OFF (reasoning actuator INERT). **NOTE: michelle's RUNNING process predates the Track-R
  changes** — they load on her next restart and stay inert (recommend_mode off) until set.
- **Baseline observed:** resting uncertainty ~0.15 → deliberation ~0.07 → 'low' band
  (the downgrade-at-baseline issue → Phase-2 deadband).

### 15.4 Next actions (Phase 1, both tracks; see §13/§14)
1. **Track R — `/chat` RCT+covariate eval rig.** Fixed task suite via `/chat`, arms
   {controller-off/on/randomized} + baselines {fixed/uncertainty-only/competence-shuffled},
   ambient-pressure covariate, dual-judge (reuse nmem-bench), paired bootstrap.
   **Design point to resolve FIRST:** RCT needs PER-REQUEST arm control, but
   `recommend_mode` is env-level (global). Either add a per-request arm override to
   `/chat`→`converse` (a `metacog_arm`/directive-override param — clean, small) or batch
   per-arm with restarts (crude, confounds ambient pressure across restarts). Recommend
   the per-request override. This is a design decision worth a codex design pass.
2. **Track A — implement `nmem-bench/activation_bench/`** per §14 (read-only, no restart;
   `spread_activation(skip_plasticity=True)`; embedding-cosine relevance; validate proxy
   vs ~30 hand-labels before trusting the headline).
3. Then **calibrate** (deadband + bands from rig data) and **flip actuators active** under
   the rigs (`recommend_mode=canary→active`, `activation_mode=active`), measured.
4. Phase 3: build **2c** competence writer per revised §12 (deterministic venture tag) →
   re-run rigs WITH competence = the C14 answer. Phase 4: defer (§5-bis) / L5 / L6 / L7.

---

## 16. Track R design — `/chat` RCT rig, per-request arm control (review before build)

> **REVISED per codex design review 2026-09-10 — read §16.7 first.** The review found the
> initial rig **cannot answer C14 yet**: on the current wiring `deliberation` is a pure
> function of `uncertainty_pressure`, so the `on` arm and the `uncertainty_only` baseline are
> BEHAVIOURALLY IDENTICAL (competence needs `venture`+`domain`, unwired in `_metacog_extra`;
> prediction signals unwired). The first Track-R experiment is therefore **actuator
> validation + safety + measurement infrastructure**, NOT the self-model-vs-scalar test. C14
> is **Phase-3-contingent** (it needs competence threaded so `on` ≠ `uncertainty_only`).
> §16.1–16.6 below are the ORIGINAL draft; §16.7 is the corrected contract that supersedes
> them where they conflict.

Wires the REASONING_EFFORT actuator (the lever `/chat` can see, §13.1) into an RCT that
assigns each request independently to an arm. This section fixes HOW the arm is controlled
per-request, because `recommend_mode` is process-global; everything else in the rig (task
suite, judging, stats) is standard and deferred to the runner.

### 16.1 The problem with the obvious approaches
- **`recommend_mode` is env-level.** Set once at process start → every request in the
  process gets the same treatment. Can't randomise per-request within one michelle process.
- **Restart-per-arm confounds the covariate.** michelle's ambient drive pressure (the
  uncertainty/coherence signals `gather_signals` reads) drifts between restarts and over
  wall-clock. Batching all of arm A then all of arm B means arm ≡ time ≡ ambient-pressure —
  the exact covariate the RCT exists to control leaks into the arm assignment. Also slow.
- **Rig-computes-the-scalar is WRONG for C14.** If the rig precomputes each arm's
  `reasoning_effort` and just passes a scalar, the RCT tests a *copy* of the controller, not
  the controller. Worse, arms `on`/`uncertainty_only`/`competence_shuffled` depend on
  michelle's LIVE self-state at request time (drives, capability tiers) — the rig can't read
  those; only the stack can. The RCT must exercise the REAL `compute_directive` ∘
  `bind_directive` path or it proves nothing about the self-model.

### 16.2 Design: a per-request `arm` override on the existing seam
`control_recommendations(context)` already takes a per-call dict. Add optional
`context["arm"]` that, **for that call only**, supersedes `recommend_mode`. Absent → the
current env-gated behaviour, unchanged. Arms are computed IN nmem-sym (real path); the rig
only names the arm and, for the shuffle, supplies the permuted competence.

Arm dispatch inside `control_recommendations` (all after the existing try/`from nmem_sym
import metacog`):

| `arm` | behaviour | what it isolates |
|---|---|---|
| `None` (default) | env-gated path (today's code) — **production unchanged** | — |
| `"off"` | return `{}` | the null (no controller) |
| `"on"` | `bind_directive(directive_for(ctx), actuators)`, returned regardless of `recommend_mode` | the full self-model controller |
| `"fixed:<level>"` | return `{"reasoning_effort": <level>}` if in actuators, else `{}` | allocation vs amount (equal-cost) |
| `"uncertainty_only"` | `compute_directive(_only_uncertainty(signals), ctx)` → bind | full model vs bare scalar |
| `"competence_shuffled"` | `compute_directive(_with_competence(signals, override), ctx)` → bind | competence's marginal signal (Phase 3) |

Signal transforms are pure helpers in `metacog.py` (not the rig):
- `_only_uncertainty(s)` = `replace(s, stance=None, success_rate=None, evidence=None,
  known=None, ambiguity_ratio=None, recent_surprise=None, coherence_pressure=None,
  named_contradiction=False)` — keeps ONLY `uncertainty_pressure`. Same `compute_directive`,
  impoverished input = the sharpest C14 baseline.
- `_with_competence(s, ov)` = `replace(s, stance=ov["stance"], success_rate=ov["success_rate"],
  evidence=ov["evidence"], known=ov["known"])` from `context["competence_override"]` — the
  rig permutes competence across the suite while everything else stays real.

So the arm'd path is exactly: `gather_signals` → (optional pure signal transform) →
`compute_directive` → `bind_directive`. Same functions the live controller uses. `off` and
`fixed:` short-circuit before `compute_directive`.

### 16.3 Safety — production must stay untouchable
- **Defense-in-depth flag `metacog_eval_enabled` (new, default off).** `arm` in the context
  is HONOURED ONLY when this flag is on. Off → `arm` is ignored, behaviour is exactly the
  env-gated path. A stray/injected `arm` param can never perturb an agent that hasn't opted
  into eval. michelle is the only agent that will ever set it, and only during an eval
  window. (DJ-AI / Refinery on older nmem-sym never even have this code.)
- **`arm=None` is byte-identical to today** — the dispatch is a guarded prefix; the existing
  body is the `else`.
- **Fail-open preserved:** the whole method stays in its `try/except → {}`. A malformed arm
  or missing `competence_override` fails open to `{}` (no directive), never raises.
- **Randomisation, assignment, and the competence permutation live in the RIG**, not the
  stack. The stack honours one explicit arm per call. No global eval state in nmem-sym.

### 16.4 Threading (all new params default None → no behavioural change)
`/chat` body gains optional `metacog_arm: str | None`, `metacog_competence_override: dict |
None` → `converse(..., metacog_arm=None, metacog_competence_override=None)` →
`_metacog_extra(runtime, message, arm=None, competence_override=None)` → adds
`{"arm": ..., "competence_override": ...}` to the context it already builds. michelle's
normal turns pass neither → identical to now.

### 16.5 The binary-actuator subtlety (a rig-side measurement rule, flagged so it isn't lost)
On Qwen (michelle's brain), `reasoning_effort` collapses to BINARY thinking on/off
(`_apply_family`, §backend). So "equal compute" is NOT a constant middle `reasoning_effort`
level. The `fixed` baseline must match the ON-arm's **observed thinking-ON rate**: run `on`
first, record the fraction of turns that mapped to think-on (medium/high), then the `fixed`
arm turns thinking on for that same fraction of requests via a seeded Bernoulli (arm value
`"fixed:medium"` on selected requests, `"fixed:low"` otherwise) — so total thinking-token
budget matches and the comparison isolates *allocation* from *amount*. A constant `medium`
would give the fixed arm MORE compute than `on` and make the controller look worse than it
is. This is the rig's job; the seam just honours whatever `fixed:<level>` it's handed.
(Note: `Math.random`-style unseeded RNG is unavailable in the workflow layer but the rig is
plain Python — seed it explicitly for reproducible arm assignment.)

### 16.6 What this section does NOT decide (rig runner, deferred to build)
Task suite selection, dual-judge reuse from nmem-bench, paired-bootstrap/Wilcoxon on the
per-arm judged scores, and the ambient-pressure covariate capture (log the live
`deliberation`/pressures per request for the regression). Standard; specified at build time.
The ONE architectural decision — per-request arm control without perturbing production — is
§16.2–16.4 above and is what the codex design pass should tear at.

### 16.7 codex design-review disposition (2026-09-10, `codex-cli 0.153.4`, read-only)

Adversarial pass on §16 before build. 4 P1 / 5 P2 / 1 P3. The per-request seam is **viable**;
the METHODOLOGY claims were over-stated. Corrected contract below — this supersedes §16.0–16.6
where they conflict. Every finding is dispositioned; nothing waved off.

**P1-1 (accepted, reshapes the plan) — `on` ≡ `uncertainty_only` today.** `_metacog_extra`
passes no venture/domain → `gather_signals` reads no competence; prediction signals unwired;
coherence doesn't feed `deliberation` (only `seek_corroboration`); `/chat` honours only
`reasoning_effort`. So both arms compute `deliberation = _W_UNCERTAINTY·clamp(uncertainty)`
= identical. More trials can't recover an absent treatment contrast; `competence_shuffled` vs
an `on` that has no competence tests *injected-vs-absent*, not *alignment*. **THE SAME HOLDS
FOR TRACK A** — `activation_params_for` reads only `directive.deliberation`, and the gate has
no venture/domain either, so gate-active ≡ uncertainty-only there too. → **Reframe: the first
experiment on BOTH tracks = actuator validation + machinery + measurement, explicitly not
C14.** C14 (full-model − scalar) is **Phase-3-contingent**: it becomes answerable only once
venture/domain + scoped competence (and/or prediction signals) are threaded so `deliberation`
has a non-uncertainty input. Doc headline + roadmap updated to say so.

**P1-2 (accepted) — matching thinking-ON *rate* ≠ equal compute.** Seeded Bernoulli matches
the rate in expectation, not the realized count; equal counts match only initial ceilings and
only under identical/stratified budgets; the empty-truncation **retry keeps the raised
`max_tokens`**, so a 700-tok request can become 1024 (think-on) + another 1024 (think-off
retry) + a second prompt eval. → **Distinguish equal-INITIAL-budget from equal-REALIZED-cost.
Use fixed-count randomized allocation within budget strata for the former; RECORD tokens,
attempts, latency across BOTH backend calls for the latter; make cost-equivalence a MEASURED
acceptance gate, not a corollary of ON-rate matching.**

**P1-3 (accepted, new build item) — the per-request measurement contract is missing.**
`control_recommendations` returns only recs; `active` doesn't log the directive; canary logs
rounded deliberation + truncated task only; `off`/`fixed` skip gathering entirely; and
`backend.chat` discards `usage`, returns bare text. So the rig can't get the pressure
covariate, can't tell deliberate-`off` from fail-open-`{}`, can't verify the applied
treatment, can't harvest competence tuples. And arm-TRANSFORMED deliberation is
treatment-dependent → invalid as a baseline covariate. → **Add an eval-only, request-linked
AUDIT CHANNEL (new): per request emit {request-id, assigned arm, UNTRANSFORMED signals + read
timing/version, transformed directive, input/error status, applied backend settings,
all-attempt usage}. Gather baseline (untransformed) signals CONSISTENTLY across ALL arms
(incl. `off`/`fixed`) so the covariate is arm-independent. `backend.chat` returns `usage`
(all attempts) under eval. Channel stays OUT of prompts and judge inputs.**

**P1-4 (accepted, correctness) — arms disagreed on the master switch.** `on` goes through
`directive_for` (enforces `metacog_enabled` → neutral DISABLED when master off), but
`uncertainty_only`/`competence_shuffled` call `compute_directive`→`bind_directive` directly
(no master check) and `fixed:` applies unconditionally. With eval-on + master-off that
silently turns the full-controller arm into the null while the ablations still fire. → **ONE
gate policy for every arm: an override requires BOTH `metacog_eval_enabled` AND
`metacog_enabled`; the override supersedes only `recommend_mode`, never the master. Record
config-disabled as its own status so the rig never counts it as a valid treatment.**

**P2-5 (accepted) — real-controller execution proves FIDELITY, not causal ISOLATION.**
Dropping signals changes deliberation MAGNITUDE, not just its source (unc 0.5 + amb 1 + surp 1
→ 0.75 = think-on; unc alone → 0.25 = think-off), so a "win" can be pure extra compute.
Shuffling full competence tuples preserves the marginal but not the thinking-rate (competence
interacts with uncertainty via clamp/threshold), and tests *correct alignment* not *presence*;
note `success_rate` contributes no deliberation adjustment (stance/known/evidence do). →
**Name each estimand precisely; apply the equal-cost criterion to full-vs-scalar and
full-vs-shuffled too; describe `uncertainty_only` as the controller's INPUT ABLATION, not
"the strongest scalar baseline"; flag that Track A's `clamp(uncertainty)` construction is
numerically different again.**

**P2-6 (accepted) — default chat continuity contaminates trials.** `converse` reads continuity
and writes an agent-keyed checkpoint containing the answer; an earlier arm's output can enter
a later arm's prompt, and concurrent completion order decides which checkpoint wins. A distinct
`session_id` alone does NOT isolate the checkpoint. → **Rig runs with `continuity=False` and
independent per-trial histories.**

**P2-7 (accepted) — "run `on` first" reintroduces the §16.1 time confound.** If those
outcomes become the comparison group, arm ≡ wall-clock pressure again; if calibration-only,
their ON-rate may not represent the scored window. → **Separate CALIBRATION from SCORED
evaluation; freeze the baseline allocation rule; interleave scored arms within task/time
blocks; verify realized-treatment + cost balance post-hoc. Paired stats require actual matched
task observations — random assignment alone doesn't create pairs (use within-task blocking).**

**P2-8 (accepted) — isolation needs a scope + compat contract.** `config.settings` is a
process-global singleton and bridge overrides mutate it → enabling eval on one bridge enables
override-handling for every bridge in the process (process opt-in, not agent opt-in). And
§16.4's None-valued context keys change the payload custom providers see even on ordinary
turns (weakens "byte-identical"). → **Scope eval authorization to the bridge/runtime (not the
global singleton) OR require an isolated eval process; michelle is single-process/single-agent
so either suffices for her, but the seam is written bridge-scoped. OMIT absent optional keys
from the context. For eval-disabled OR `arm=None`, execute the EXISTING body verbatim —
including the mode check, canary logging, and return semantics.**

**P2-9 (accepted) — the outer try/except doesn't REJECT malformed arms.** `fixed:garbage`
returns without raising; `known="false"`/non-finite evidence survive construction and skew
decisions; an unknown arm could fall through to the active production path. → **Explicit
ALLOWLISTS for arm names and `fixed:<level>` levels; full competence-tuple validation
(required keys, finite bounded numerics, `known` a real bool); unknown/invalid arm → `{}`
recorded as REJECTED (distinct from intentional `off`). Skip all override validation when
eval is disabled.**

**P3-10 (accepted) — `_only_uncertainty` wasn't actually uncertainty-only.** It omitted
`predicted_success` (present in `SelfSignals`, unwired but counted by `is_empty()`). →
**Construct positively: `SelfSignals(uncertainty_pressure=s.uncertainty_pressure)` — an
explicit whitelist, not a field-by-field `replace(..., None)`.**

**Confirmed SOUND (codex, source-probed) — keep as-is:** `is_empty()` counts `uncertainty=0.0`
(no neutralisation bug); no `decision_confidence` confound (reasoning binding never reads it;
coherence not in `n_pressures`); per-request transforms need no shared mutable state (fresh
dicts + frozen replaces are concurrency-safe); live pressure reads aren't a race BUT are not
the versioned combined snapshot §4.3 promises — **capture the actual per-request inputs, don't
assume identical snapshots** (folded into P1-3's audit channel); a false eval gate preserves
production IFF it bypasses ALL arm parsing/transform and reaches the untouched legacy path
(P2-8); the Track R / Track A actuator split is correct.

**Net effect on the build order.** The elaborate RCT is premature as a C14 test — it would
compare an arm against a clone of itself. The genuinely valuable, non-throwaway Phase-1
Track-R deliverables the review leaves standing are: (1) the **safe per-request arm seam**
(gate policy P1-4, allowlist/validation P2-9, byte-identical-off P2-8, whitelist transform
P3-10); (2) the **measurement/audit channel** (P1-3) + `usage` return (P1-2); (3) an
**actuator-validation run** (does deliberation vary? does think-on vs off/fixed move judged
quality at MEASURED equal cost?) with the continuity/interleaving/calibration discipline
(P2-6/7). The **C14 self-model contrast waits on Phase 3** (thread venture/domain + scoped
competence into `_metacog_extra`'s `ControlContext`), which is what makes `on` ≠
`uncertainty_only` in the first place. This argues for pulling the competence threading
forward — see the sequencing decision recorded with the founder.

---

## 17. Track R actuator-validation rig — design (review before build)

The founder chose the actuator-validation slice (§16.7 net effect). This section designs it.
Writing it surfaced a **hard truth that reshapes the slice** and must be settled before code.

### 17.1 The controller can't allocate *across tasks* yet (the ambient-input problem)
`/chat`'s directive is computed by `gather_signals` from michelle's **ambient** drive pressure
(`symbol_concerns`), NOT from the task text. Two consequences:
1. Within one eval window michelle's ambient uncertainty is ~constant (canary baseline
   ≈0.15 → deliberation ≈0.07 → `low` → think-OFF). So the `on` arm applies the SAME effort
   to every task, and at baseline that effort is "off". `on ≈ off ≈ fixed:low` — **no contrast
   to measure.**
2. Even if ambient pressure were higher, it wouldn't be *correlated with which task needs the
   effort* (it's not task-derived), so `on` can't demonstrate BETTER ALLOCATION than a fixed
   equal-cost arm. Allocation quality needs a task-correlated input — which is exactly what
   competence (venture/domain, Phase 3) would supply.

So a naive "on vs off vs fixed" RCT is **not cleanly answerable now**. Splitting honestly:

### 17.2 Two sub-experiments
- **R1 — Actuator characterization (answerable NOW; no controller).** Two effective treatments
  on stock Qwen — **think-off** (`off`/`fixed:low`) vs **think-on** (`fixed:medium`≡`fixed:high`,
  same 1024 ceiling; see §17.6 P2-4) — over a difficulty-STRATIFIED task suite. Question:
  *does think-on change judged quality and cost DIFFERENTLY across difficulty strata?*
  **(Corrected per §17.6 P1-1 — NOT a global pass/fail: a uniform average loss does not
  falsify selective allocation.)** R1's deliverable is the think-on−think-off quality/cost
  delta PER stratum — the *exploitable benefit variation* a competence/uncertainty controller
  would later need; a flat-zero gradient everywhere is the only result arguing no allocation
  headroom. R1 also **calibrates the cost table** (tokens + latency, from `usage_sink` + the
  rig's end-to-end timing) every downstream equal-cost comparison needs. Uses the seam's
  `off`/`fixed:` arms + audit — no controller, no ambient dependence.
- **R2 — Controller allocation (GATED on task-correlated input).** Arms `on` / `off` /
  `fixed-equal-cost` at the ON-arm's realized think-on rate. Only meaningful once `on`'s
  effort *varies across tasks in a way correlated with need*. Two ways to get there:
  (a) **induce** ambient uncertainty per-trial (invasive, confounds ambient with treatment —
  weak); (b) **Phase 3** — venture/domain + scoped competence make `deliberation`
  task-correlated (the principled path). **Recommendation: R2 waits for Phase 3.** R2-via-
  induction is a fallback only if Phase 3 slips and we need an early controller signal.

Net: **build + run R1 now.** It's the honest answerable-now experiment, it retires the
"is the lever even useful" risk, and it produces the cost calibration R2/Phase-3 depend on.

### 17.3 R1 methodology (the parts §16.6 deferred)
- **Task suite:** a fixed YAML of N tasks spanning difficulty tiers (easy factual → multi-step
  reasoning → genuinely hard/ambiguous), each with a rubric or reference for judging. Tasks
  must be answerable from michelle's grounding (her memory tiers) — this is quality-under-
  effort, not a knowledge test. Tag each task with an a-priori difficulty tier (a covariate).
- **Arms per task:** `off`, `fixed:low`, `fixed:medium`, `fixed:high`. Every task runs every
  arm (within-task design → paired analysis). `continuity=False` + independent history per
  trial (codex P2-6). Arms **interleaved** within task/time blocks, seeded assignment order
  (codex P2-7); the rig is plain Python so seed the RNG explicitly.
- **Cost (MEASURED, codex P1-2):** read `metacog_audit.backend_calls` — sum tokens + count
  attempts + latency across ALL calls incl. the thinking-truncation retry. Report cost per
  arm; the equal-cost claim for any later on-vs-fixed is a MEASURED acceptance gate, not an
  assumption. Watch the retry path: a think-on turn that truncates to empty then retries
  think-off spends two completions — that cost is real and must be counted, and the empty→
  retry rate is itself a quality/robustness signal of the `high` arm.
- **Judging:** reuse nmem-bench's dual-judge over {task, reference/rubric, answer}; judge is
  BLIND to arm and never sees `metacog_audit` (codex P1-3: audit stays out of judge inputs).
  Score = quality (rubric adherence / correctness / completeness). Randomize answer order.
- **Stats:** paired-within-task deltas (fixed:L vs off, fixed:M vs fixed:L, fixed:H vs
  fixed:M) via paired bootstrap / Wilcoxon; difficulty tier as a covariate/stratum. Headline:
  the quality–cost curve per difficulty tier (does effort buy quality, and where).
- **Safety:** eval-only (`NMEM_SYM_METACOG_EVAL_ENABLED=1` + master, on michelle for the
  window only); `arm=None`/eval-off byte-identical; nothing deployed to any other consumer.

### 17.4 Location & shape
`nmem-bench/reasoning_bench/` (tasks.yaml, run_reasoning_bench.py, judge reuse from
nmem-bench/judge, analysis.py). Rig hits michelle `POST /chat {message, metacog_arm,
continuity:false}` and reads `metacog_audit` from the response. Clone the A/B-over-configs +
paired-scoring scaffold from `spwig_bench`. Keep R1's runner arm-agnostic so R2/Phase-3 reuse
it by adding the `on`/`fixed-equal-cost` arms.

### 17.5 To settle in the codex design pass
Is R1 the right answerable-now experiment, or is there a cleaner controller test that doesn't
need Phase 3? Is the within-task paired design sound given per-trial ambient drift (michelle's
state moves between a task's arm-trials)? Does judging blind-to-arm fully close the leakage
codex P1-3 flagged? Is "quality-under-effort" confounded by michelle's grounding varying per
turn (memory retrieval is query-, not arm-, driven — should be arm-invariant, but verify)?

### 17.6 codex design-review disposition (2026-09-10, §17 rig, read-only)

3 P1 / 6 P2. Verdict: "R1 is worth building as a characterization PILOT; §17 does not yet
support using its result to stop or justify Phase-3." All folded. Supersedes §17.1–17.5 where
they conflict.

**P1-1 (accepted, reframes R1's PURPOSE) — an average actuator loss does NOT falsify selective
allocation.** §17.2's "if uniform think-on doesn't beat think-off the lever is worthless" is
false: think-on could lose 1pt on 90 easy tasks and gain 5pts on 10 hard ones — uniform loses,
yet selecting the hard 10 wins (that gradient is exactly what a controller exploits). → **R1's
purpose is NOT a global pass/fail. R1 estimates the quality+cost delta of think-on vs think-off
WITHIN predefined difficulty strata — i.e. it measures the EXPLOITABLE BENEFIT VARIATION a
controller would need. Drop all "worthless"/"rescue" language.** Claiming allocation headroom
requires held-out evidence of benefit variation; R2 must then show the controller's real
signals *identify* it. Replace "beat at equal quality" with a defined quality-gain-per-cost
criterion (or a noninferiority margin).

**P1-2 (accepted, adds build work) — query-driven retrieval ≠ matched grounding.** converse
builds context BEFORE the arm rec (so effort doesn't change retrieval — good), but it rebuilds
LIVE context every trial: PromptBuilder reads tiers separately and silently empties a section
on error; LTM/journal reads UPDATE access metadata (trial N mutates state for N+1 = carryover);
search ordering has no deterministic tie-breaker. So two arms of the SAME task can get
different grounding, and trials aren't independent. → **Freeze/replay each task's assembled
grounding for the primary comparison (all arms see byte-identical context), OR capture the
assembled-prompt hash per trial and discard/flag arm-mismatched tasks. Record input-message
hashes + retrieval-failure flags. Verify answerability from the RENDERED context, not just
"the fact is somewhere in memory."** Build implication: an eval-only hook in converse to
capture (or inject) the assembled messages. Freezing also fixes the access-metadata carryover.

**P1-3 (accepted) — no power/decision rule.** N unspecified; tests named without a minimum
worthwhile effect, equivalence margin, or primary endpoint → a null result would be
misread as "useless," worst after tier-splitting. → **Two-stage: (a) a PILOT — judge
calibration + variance estimate + prompt-equality verification + empty→fallback rate; then
(b) a PRE-REGISTERED scored run freezing the primary think-off vs think-on contrast, task
mix, acceptable cost, smallest meaningful quality effect, failure scoring, and N (powered
from pilot variance); power any difficulty×treatment interaction SEPARATELY. Report CIs and
"inconclusive" when a useful effect can't be excluded. Judges and repeated generations are
NOT extra independent tasks.**

**P2-4 (accepted) — 4 labels ≠ 4 doses.** On stock Qwen (michelle's endpoint) off/fixed:low →
think-off; fixed:medium/fixed:high → think-on at the SAME 1024 ceiling. So medium vs high is
not a dose contrast, and think-on also raises headroom (700→1024) — R1 confounds thinking-mode
with completion-headroom + the retry. → **Treat R1 as TWO effective treatments: think-off vs
think-on. Keep the label pairs (off≟fixed:low, medium≟high) only as seam/equivalence checks.
Define the primary estimand as the DEPLOYED policy ("thinking + token floor + empty-retry
recovery"), not "thinking in the abstract"; add a common-ceiling (raise off's max_tokens to
1024) comparison if attributing gains to thinking specifically matters. Preflight the endpoint
— the forwarded reasoning_effort could matter on a non-stock server.**

**P2-5 (accepted) — retry mixtures: interpret, don't exclude.** A think-on trial that truncates
to empty then retries think-off DELIVERS a think-off answer at extra cost. → **Keep EVERY
assigned trial in the primary (policy) analysis. Separately report, by difficulty:
first-attempt-nonempty, empty→fallback, final-empty/error, nonempty-truncation. Conditional
"successful-thinking-only" quality is descriptive. Empty-rate at this ceiling may be the main
operational finding — but it does NOT prove thinking is intrinsically useless.**

**P2-6 (accepted, adds instrumentation) — cost underspecified + R2 wording relapsed.**
usage_sink has no latency, and records only AFTER a response (a timed-out attempt logs
nothing). And §17.2's R2 line said "equal cost via think-on rate" — the exact equivalence
§16.7 rejected. → **Record per-attempt AND end-to-end elapsed time + missing-cost/error flags
(the rig, as HTTP caller, can time end-to-end trivially; per-attempt needs a small backend
add). Sum prompt+completion tokens across attempts separately. Declare the constrained
resource (tokens | priced usage | latency) and report latency distributions alongside tokens.
For R2: calibrate the task-blind baseline on SEPARATE data and VERIFY realized cost-equivalence
on the scored mix — never match individual trials on realized length/cost.**

**P2-7 (accepted) — arm-blindness ≠ judge validity.** think-on answers may be longer/structured;
two judges can share a verbosity bias. The nmem-bench judge prompt scores CODING changes/tests
— not reusable for QA answers. → **Reuse the judge TRANSPORT only; write task-specific atomic
correctness/completeness criteria (evidence per point), prefer objective checks. Validate the
judge with content-equivalent concise/verbose pairs + polished-but-WRONG controls; manually
audit a blinded sample + all disagreements; predefine aggregation. A common requested answer
format helps; post-hoc length-matching is a SENSITIVITY analysis only (length is
treatment-dependent and may carry real completeness).**

**P2-8 (accepted) — seeded order = reproducibility, not drift control.** The fixed arm doesn't
use ambient signals (so ambient drift alone doesn't invalidate pairing — confirmed), but live
memory/persona drift + stochastic generation + longer think-on trials pushing later trials
later in time can imbalance one seed. → **Counterbalance treatment positions within short
task/time blocks, repeat across blocks, keep timestamps + prompt hashes; BOOTSTRAP over
independent task/block units (not per-score). A mixed model isn't mandatory; blocked
randomization analysis suffices. Neither a covariate nor a model repairs carryover — P1-2's
freeze does.**

**P2-9 (accepted, refines the R2 gate) — "not task-derived" ≠ "can't predict allocation."**
Ambient state COULD predict think-benefit (e.g. via memory availability) — needs evidence, not
assumption. BUT the mapping still supports deferral NOW: uncertainty alone gives d=0.5·clamp(u),
medium starts at 0.34 → think-on needs u≥0.68, high is unreachable from uncertainty alone; a
baseline that never crosses 0.68 yields no contrast. → **Gate R2 on DEMONSTRATED treatment
variation + adequate state coverage (not Phase-3-completion per se). R1 can cheaply test
whether naturally-observed baseline pressure MODIFIES the randomized treatment benefit; if
enough state variation exists, a held-out cost-matched ambient-policy eval is possible without
induction. At flat-low baseline it is not — so defer, but for the measured reason.**

**Confirmed SOUND:** the R1/R2 separation; fixed arms bypass ambient selection; retrieval
precedes arm application; continuity isolation; counting retry cost; measured cost-equivalence;
the activation gate needs its OWN eval (can't substitute for Track-R controller evidence);
Phase 3 is the principled signal source but doesn't itself guarantee threshold crossings.

**Net build contract for R1 (pilot-first):** two treatments (think-off/think-on) over a
difficulty-STRATIFIED grounded suite; FROZEN/replayed grounding with prompt-hash verification;
keep all trials incl. empty→fallback (report the breakdown by difficulty); cost = prompt+
completion tokens (all attempts) + latency, with error flags; a QA-rubric judge validated
against length-bias; counterbalanced blocked randomization, bootstrap over task/block units;
PILOT (calibrate judge + variance + prompt-equality + empty-rate) → pre-registered scored run.
R1's deliverable = the think-on−think-off quality/cost delta PER difficulty stratum (the
exploitable-variation estimate), NOT a global lever verdict.

---

## 18. Phase 3 build plan — competence into deliberation (the C14 unlock)

**Why now.** R1 (§17) and Track A (§14) independently hit the SAME wall: `deliberation` is a
pure function of ambient `uncertainty`, so it does not vary per task/item — which makes the
`on` arm ≡ `uncertainty_only`, `gate_active` ≡ `fixed_compute`, and the whole "does the
self-model allocate BETTER than a bare scalar" (C14) question unanswerable. Phase 3 makes
`deliberation` a function of **scoped competence** too, so it varies per item and C14 becomes
testable. Four pieces; only Piece 1 is the "2c writer" §12 already codex-reviewed.

### 18.1 Piece 1 — the writer core (2c; §12, reviewed — building now)
Bridge accrues REAL scoped competence from outcomes. Verified against current code
(`bridge.record_action_outcome` 2282, coarse `_record_capability_from_outcome` 2345, store
`record_scoped_capability_outcome`/`assess_scoped_capability` gated on
`metacog_scoped_competence_enabled`):
- **Extract scope before the episode forward** — `kwargs.pop("venture"/"domain")` at the top
  of `record_action_outcome`, so `episodes.record_action_outcome(**kwargs)` never sees the
  unknown fields (§12.1 #1 TypeError).
- **`_record_scoped_capability_from_outcome`** writes `capability=""` + the EXECUTING
  `agent_id` (`self._agent_id`) — the exact key the reader does an exact-match lookup on
  (§12.3 #2), NOT the coarse writer's `capability=action_type`/`agent_id=""`.
- Gated + best-effort + same status filter (`success|failure|error`, excludes `blocked`);
  one recording owner (the experiential sink), attempt-unique id (§12.3 #4).
- **Exit criterion = read-after-write (§12.5):** 5 attributed outcomes through the writer →
  `assess_scoped_capability` returns `known=True` with the right stance. This validates the
  writer independent of any /chat threading.

### 18.2 Piece 2 — upstream scope source (goal/target → pursuit → outcome kwargs)
The writer is inert until something puts `venture`/`domain` INTO the outcome kwargs. §12.3 #3:
explicit scope on the goal/target at creation, inherited by pursuit — deterministic, no
classifier. Host-initiated goals take scope from the `ControlContext`; drive-created goals
from the originating concern's scope when one exists; absent → coarse-only (no fabrication).
This is the follow-up after Piece 1's core lands + tests green.

### 18.3 Piece 3 — reader threading for the eval (the part §12 didn't cover)
The C14 measurement runs through the CHAT actuator, but `_metacog_extra` builds a
`ControlContext` with NO venture/domain, so `gather_signals` never reads competence. Two
regimes:
- **Eval (now):** the rig TAGS each task with `(venture, domain)` and passes them in the
  `/chat` body → `_metacog_extra` → context. Deterministic, controlled, no classifier — the
  right call for an RCT. (Small thread: `/chat` + `_metacog_extra` accept optional
  venture/domain, default None → production unchanged.)
- **Production chat (deferred):** deriving domain from a free-text turn is a classifier/
  embedding-match problem §12 deliberately avoided; out of scope for the eval.

### 18.4 Piece 4 — the C14 measurement (what actually answers the question)
Arms over a **domain-spanning** suite (tasks where michelle has GENUINELY DIFFERENT
competence): `uncertainty_only` (ablate competence), `on` (uncertainty + competence), and
`competence_shuffled` (competence present but MIS-aligned — the null that isolates alignment
from mere presence, §16.7 P2-5). C14 is won iff `on` beats BOTH `uncertainty_only` AND
`competence_shuffled` at MEASURED equal cost. The arm mechanics + `competence_override`
injection are ALREADY BUILT in the seam.

**The real open question (for codex): where does the eval's competence signal come from?**
- **(a) Real accrued** — Piece 1+2 let michelle build competence from her own pursuit outcomes.
  Legitimate, but sparse/slow and uncontrolled: michelle may not have balanced strong/weak
  cells across the suite's domains for a long time.
- **(b) Seeded** — record synthetic scoped outcomes to establish known-strong / known-weak
  cells before the run. Controlled + fast, but the competence is stipulated, not earned.
- **(c) Injected per-request** — `competence_shuffled`/an aligned variant supplies the tuple
  at request time (no writer/reader needed). Most controlled; but "aligned" competence must
  come from somewhere — if we DEFINE it ∝ difficulty, `on` becomes an oracle-difficulty signal
  and the test risks circularity ("does a correct difficulty hint help?" ≠ "does michelle's
  earned self-model help").
The tension: the FULLY-legitimate C14 wants (a) REAL competence; the CLEANEST/fastest wants
(c) injected. Likely answer: build Piece 1 (real writer) now regardless; for the eval, use
(b) seeded cells derived from michelle's REAL coarse/scoped history where it exists, and be
explicit that a stipulated-competence run tests "accurate self-assessment helps allocation"
(a weaker but real claim) while the earned-competence run is the full C14. **Codex should
pressure-test which of (a)/(b)/(c) yields a non-circular C14 and how to word the claim.**

### 18.5 Sequencing
Piece 1 (writer core, reviewed) → codex-review the diff → land. Then this §18 gets a codex
DESIGN pass for Pieces 2–4 (esp. §18.4's competence-source question) before building them —
same discipline as §16.7/§17.6.

### 18.6 codex design-review disposition + C14 preflight (2026-09-10)

Adversarial pass on §18 (4 P1 / 4 P2). **Headline: threading competence does NOT by itself make
C14 testable** — three independent reasons, all folded. A cheap preflight (below) confirms the
first empirically. This supersedes §18.4's "already built" + "automatically unlocks" wording.

**C14 PREFLIGHT (ran the real `compute_directive` + Qwen band mapping; codex P1-1).** Does
competence ever flip the binary think decision (delib ≥ 0.34)?

| ambient u | absent | strong n5 | strong n20 | weak n5 r.2 | weak n14 r.2 | weak n20 r.2 |
|---|---|---|---|---|---|---|
| 0.15 | off | off | off | off | **ON** | **ON** |
| 0.30 | off | off | off | off | **ON** | **ON** |
| 0.50 | off | off | off | **ON** | **ON** | **ON** |
| 0.68 | **ON** | off | off | **ON** | **ON** | **ON** |

Reading: at michelle's ~0.15 baseline, ONLY a **mature weak cell (evidence ≥ 0.66 ⇒ n ≥ 14 at
success ≤ 0.4)** flips think-ON; strong cells only ever SUPPRESS (delib→0, a no-op when already
off). Competence differentiates richly only at elevated uncertainty. **⇒ C14 is testable on this
binary actuator ONLY with genuinely-weak, well-sampled cells, or at higher ambient uncertainty.**
Adopt a hard **go/no-go GATE**: before the expensive eval, run the frozen suite's ACTUAL cells ×
observed uncertainty through the controller+backend and require task-level differences in
`enable_thinking`. If none, C14 is untestable without recalibrating bands/weights or raising u —
learn that for ~free, not after a full build.

**P1-2 (accepted) — the scalar ablation is not a cost-matched comparator.** At u=0.15
`uncertainty_only` is entirely think-off; a competence policy that ADDS think-on can't be
"equal cost" vs an all-off baseline (quality bought with compute). → Keep the raw
`uncertainty_only` arm as the INPUT ABLATION, but add a separately-specified **cost-calibrated
uncertainty-only allocation policy** (fitted on calibration data to the same think-on rate;
task-blind fixed-count randomized allocation to resolve ties at flat u). Freeze policies before
scoring; require measured cost-equivalence within a declared margin or report the trade-off.

**P1-3 (accepted) — synthetic "alignment" can't establish EARNED self-model value.** Defining
"weak" from eval difficulty makes `on` a designer-supplied difficulty oracle (circular for the
"michelle learned it" claim). Injection (c) is fine ONLY as a faithful transport of an
INDEPENDENTLY-EARNED, frozen assessment; recording invented outcomes through the real writer
(b) is still fabrication. → Competence must come from michelle's outcomes on a **disjoint
calibration set** (fixed execution policy, independently-scored success), frozen before
held-out eval. Natural correlation of earned estimates with held-out difficulty is legitimate
prediction, not circularity.

**P1-4 (accepted) — pursuit competence may be unreadable/irrelevant to the QA eval.** Key
mismatch: the graph `grounding_domain` is NOT a competence-domain key; the reader needs exact
`(agent_id, venture, domain, capability='')`. Construct mismatch: the pursuit sink records
executor verification, not grounded-answer correctness. And coarse action-type aggregates can't
be reconstructed into scoped cells (info absent). → Lack of pursuit coverage forces FRESH
QA-relevant calibration evidence (or a narrower transfer claim), NOT fabrication. A coverage
manifest must link each eval task to an exact earned cell.

**P2-5 — rig-supplied scope is sound only if assigned INDEPENDENTLY of expected performance.**
A deterministic tag can still smuggle difficulty (hard→weak cell = oracle routing renamed). →
Freeze a SEMANTIC venture/domain taxonomy before observing outcomes; multiple difficulty levels
within a domain where possible; routing metadata out of the prompt; state the deployment
boundary ("control GIVEN supplied correct scope", not production inference).

**P2-6 — tuple-shuffle isn't automatically a fair null.** Moving a weak tuple to a
different-uncertainty request changes think-on counts; permuting unequal-sized domains changes
the task-weighted distribution. → Specify the permutation unit, preserve the tuple distribution,
use balanced domain blocks / uncertainty-budget strata, multiple prespecified permutations,
verify cost equivalence. The contrast is **correct vs randomized assignment of the SAME
evidence**, not real-vs-fabricated.

**P2-7 — weakness ≠ think-benefit.** A weak domain may lack recoverable grounding; different
success rates may all be "strong" → identical actions. → Retain §17.6's baseline-vs-
incremental-benefit distinction; the pilot must show benefit VARIES and that earned competence
PREDICTS it, then test the frozen policy held-out.

**P2-8 (accepted, factual fix) — the injected-aligned arm is NOT already built.** `on`
(arm_recommendations) uses GATHERED signals and ignores `competence_override`; only
`competence_shuffled` applies it. → An injected-aligned condition must use the same validated
injection path (competence_shuffled's mechanism with the aligned tuple); a separate arm or an
explicit `competence_aligned` label. §18.4's "already built" was wrong.

**SOUND:** §18.1 exact-key writer + read-after-write (Piece 1, LANDED 4b82ffe); §18.2 scope
inheritance + absent-scope fallback; §18.3's missing-chat-scope diagnosis; §18.4's insistence on
alignment-not-presence + beat-both-comparators + measured-equal-cost. NOT sound: "Phase 3
automatically yields per-item variation / unlocks C14" (too strong — P1-1); "chat threading
unlocks Track A" (Track A's scope path + actuator are separate).

**Revised plan (codex recommendation): controlled REAL ACCRUAL (accelerated variant of a) +
transport via (c).** Run michelle on a DISJOINT QA calibration set → earn genuine per-domain
outcome counts (aim for mature weak cells so the actuator can move) → freeze → inject the frozen
earned snapshot on HELD-OUT tasks. Defensible claim iff both gates pass:

> On held-out grounded-QA tasks with supplied domain scope, michelle's frozen competence
> estimates — earned from separate calibration outcomes — improved quality at equivalent measured
> cost over a cost-calibrated uncertainty-only policy and over shuffled assignments of the same
> estimates.

It does NOT demonstrate autonomous-pursuit→chat transfer, continuous self-model learning, or
production domain inference — those stay explicitly out of scope.

**Sequencing impact:** Piece 1 (writer) stays (correct + needed). Pieces 2–4 are REPLACED by:
(i) the go/no-go preflight gate on real cells; (ii) a disjoint QA calibration harness earning
scoped competence; (iii) the cost-calibrated comparator + fair-shuffle null + injected-aligned
arm; (iv) frozen-taxonomy held-out eval. This is a larger, more careful build than §18 first
implied — flag to the founder before committing to it.

### 18.7 C14 go/no-go preflight — VERDICT: NO-GO on the current setup (2026-09-10)

Founder chose the cheap preflight before any earned-competence build. Reusing R1 data + the
real controller mapping + a live michelle probe, it returns a clear **NO-GO**, blocked at THREE
independent levels — each cheaply diagnosed, saving a large futile build (the pilot-first win
again):

**Level 1 — the controller reads NO live input.** A live `/chat` probe (`arm=off`) returned
`baseline_signals` ALL null — `uncertainty_pressure=None`. Producer flags are on
(drives/concerns/concern_persistence), but **`symbol_concerns` has 0 rows**, so
`gather_signals`→`_read_concern_signals` reads nothing. (The canary's ~0.15 came from live
drive state, a DIFFERENT source than the persisted `symbol_concerns` table the controller
reads.) ⇒ deliberation=0 → think-off always; `on` ≡ `uncertainty_only` ≡ off regardless of
competence. The controller is input-starved on this path.

**Level 2 — the binary actuator's competence window is narrow** (§18.6 preflight): at plausible
u, competence flips think-ON only for a MATURE WEAK cell (evidence ≥0.66 ⇒ n≥14 at success ≤0.4);
strong cells only ever suppress.

**Level 3 — michelle is UNIFORMLY STRONG on her real domains.** Per-domain success from the R1
dual-judge scores (frozen semantic taxonomy, by topic not tier): architecture 0.88 (n=54),
cocosbotanica 0.84 (n=27), licensing 1.00 (n=27). All ≥ `STRONG_RATE=0.7` → all "strong" → no
weak cells → competence would suppress uniformly, never DIFFERENTIATE. There is nothing to route
on in her core knowledge.

**The deeper tension (codex P2-7, now concrete):** C14 needs michelle genuinely WEAK (and
well-sampled) in some domains and strong in others. Her core (Spwig) knowledge is uniformly
strong; the domains where she'd be "weak" are unfamiliar territory where thinking may not recover
missing grounding anyway. The competence→effort sweet spot on THIS actuator+agent is narrow to
empty.

**Verdict.** Do NOT build the earned-competence C14 harness yet — it would measure a null by
construction. Prerequisites, in order:
1. **Feed the controller a live uncertainty signal** — resolve why `symbol_concerns` is empty
   despite the flags (persistence not firing / cleared / read-scope), so `gather_signals` sees
   michelle's real drive pressure. Without this, NOTHING moves the controller. (Necessary for
   Track R AND Track A, and for any C14.)
2. **Obtain genuine competence CONTRAST + evidence** — a calibration set spanning domains where
   michelle is really weak (well-sampled, n≥~14) AND where thinking can actually help. If no
   such regime exists, competence-routing has no room on this actuator.
3. **Then reconsider the actuator:** the binary think on/off is the core limiter (Level 2). A
   GRADED lever (radiance `reasoning_effort`, retrieval depth, model-tier) would let competence
   modulate continuously instead of needing to cross one threshold — likely the higher-leverage
   pivot than forcing the binary case.

Piece 1 (writer, `4b82ffe`) remains correct + a prerequisite for #2. Pieces 2–4 are PARKED
behind #1–#3. Recommendation to founder: fix the uncertainty-input wiring (#1) first — it's the
root blocker for every track — then decide graded-actuator (#3) vs. hunting a weak-domain regime
(#2).

### 18.8 Root-cause investigation — why michelle's `symbol_concerns` is empty (2026-09-10)

Read-only investigation (founder: report before changing). Traced the whole path; the empty
table is NOT a broken write — it's a **source mismatch between where michelle's pressure lives
and what the controller reads.**

**The path works as designed:**
- `_maybe_flush_concerns` (bridge.py:1480) runs every drive tick (bridge.py:1197), debounced
  60s; it UPSERTS `store.serialize_native()` and PRUNES rows not in `native_keys()`.
- `serialize_native()` (concerns.py:318) persists ONLY concerns with `resolve_on_action=False`
  (native). **Mirrored concerns (`resolve_on_action=True`) — curiosity signals synced from nmem
  — are DELIBERATELY excluded** (re-derived from their durable source each sync).
- `_read_concern_signals` (metacog.py:245) — what the controller reads — sources
  uncertainty/coherence ONLY from persisted `symbol_concerns` rows (`drive='uncertainty'` /
  `'coherence'`). The canary reads the SAME `directive_for`, so canary≡controller source (the
  earlier "0.15" was just a moment a native uncertainty concern existed).

**What michelle actually generates (3h of live logs):**
- **novelty fired 132×; uncertainty and coherence fired 0×.** novelty is pinned at max (3.0 /
  0.7 threshold), re-injected +0.10 every ~5s ("emotion: approach mode") → constant `explore`.
- Curiosity→drive map (bridge.py:1323): her dominant triggers `missing_information`/`gap` →
  **novelty**; `unusual_pattern`→uncertainty, `contradiction`/`conflict`→coherence (both rare).
- So michelle's concerns are ~all MIRRORED curiosity→novelty (not persisted); native
  uncertainty/coherence concerns are near-never created (those drives are ~silent), and any that
  briefly form are low-pressure and get away-decayed/pruned (esp. across today's restarts).

**Root cause (high confidence):** michelle is in a **novelty-saturated exploration regime**. The
controller's `deliberation` is a function ONLY of uncertainty/coherence concerns read from the
persisted native-concern table — but (a) her uncertainty/coherence drives are near-silent, (b)
the concerns she does have are mirrored curiosity (mostly novelty), deliberately not persisted,
and (c) `compute_directive` doesn't even map novelty (her dominant drive) to deliberation. So
`symbol_concerns` is empty and the controller reads `uncertainty=None`. TWO structural gaps:
1. **Source gap:** the controller reads a narrow persisted slice (native uncertainty/coherence
   concerns); michelle's real, current pressure lives in the LIVE drives store + mirrored
   concerns that never reach that table.
2. **Mapping gap:** even the pressure that IS live+dominant (novelty) isn't a deliberation input
   — `compute_directive` only responds to uncertainty/ambiguity/surprise/competence.

**Fix options (NOT yet implemented — for founder decision):**
- **(A) Read live drive pressure, not the persisted table.** Point the controller's
  uncertainty/coherence read at `self._drives` (the live pressures the arbiter uses) instead of
  `symbol_concerns`. Reflects michelle's actual state; decouples from the persistence slice.
  Requires threading the drives handle into the control read (`gather_signals` takes only a pool
  today). NOTE: won't manufacture uncertainty she doesn't have — she's novelty-dominated, so
  uncertainty would still read ~0.
- **(B) Widen the deliberation mapping** to consider the dominant drive / a general arousal, not
  only uncertainty. But "novelty→think harder" is semantically wrong (novelty = explore).
- **(C) Put michelle in an uncertainty-generating regime.** The controller has no signal because
  she's calmly exploring, not grappling with hard/contradictory problems. This is the SAME
  conclusion as §18.7 L3 (need genuinely-hard domains) — an uncertainty/deliberation signal only
  arises when the task actually creates it. Ties the input problem to the C14 regime problem.

**Recommendation:** (A) is the right architectural fix (the controller should read the agent's
LIVE self-state, not a narrow persisted rumination slice), BUT it is necessary-not-sufficient:
michelle's novelty-saturation means there's little uncertainty/coherence signal to read
regardless. The real unlock is (C) — exercising michelle on tasks that GENERATE uncertainty/
coherence pressure — which is exactly the weak/hard-domain regime C14 needs anyway. So (A)+(C)
together, not (A) alone. Investigate separately why novelty is pinned at max in "approach mode"
(possible runaway) — tangential but it starves every other drive.

### 18.9 Key insight — competence is the WRONG axis for the R1 payoff (2026-09-10)

Prompted by "flick metacog_scoped_competence_enabled so work accrues scoped now." Two findings:

**(1) The flag alone is a no-op.** The scoped writer (§18.1) writes only when `venture` AND
`domain` are in the outcome kwargs. Verified: `build_experiential_sink`
(nmem/agent_core/actuation.py:44) calls `record_action_outcome` with NO scope, and nothing
else supplies it (Piece 2 unbuilt). So enabling the flag creates an empty `self_capability_
scoped` table and skips every write. michelle's autonomous pursuits also have no natural
venture/domain, and §18.6 P1-4 says pursuit-competence (executor verification) wouldn't
transfer to the QA eval anyway. Accruing USABLE scoped competence needs a deliberate
venture/domain-tagged QA CALIBRATION harness, not a flag-flick.

**(2) The deeper point — competence can't capture the signal R1 v2 found exploitable.** R1 v2
showed the reasoning-effort payoff is on HARD TASKS (+0.076 sig), a gradient that cuts ACROSS
domains (each domain has easy+medium+hard tasks). But scoped competence is aggregated per
`(venture, domain)` — ONE value per domain (capability=''), shared by all its tasks. So
domain-competence is ORTHOGONAL to task difficulty: it cannot tell a hard task from an easy one
within the same domain. Compounding it, michelle is UNIFORMLY STRONG across her real domains
(§18.7 L3), so competence wouldn't vary at all. **⇒ Routing reasoning-effort by competence would
NOT capture the R1 gain.** The signal that predicts think-benefit here is PER-TASK DIFFICULTY.

**Unifying insight across the session.** The exploitable signal is **per-task difficulty**, but
NEITHER of the controller's self-model axes provides it: competence is domain-level +
uniform-strong (orthogonal to difficulty), and uncertainty is AMBIENT drive pressure (novelty),
not task-derived (§18.8). **For C14 on the reasoning-effort actuator to work, the controller
needs a per-ITEM difficulty/uncertainty estimate** — something that rises with the specific
task's demand. Candidates: a prediction/ambiguity signal computed on the task (prediction plugin
— currently unwired into the directive), a graph-based "how well can I ground this query"
estimate, or a genuine per-turn uncertainty. Competence (the 2c/scoped work) is a real capability
but it is NOT the lever that captures the R1 payoff — so DON'T prioritise scoped-competence
accrual for this actuator's C14. Recommendation: hold 2c/Piece 2 scoped accrual; the higher-
leverage need is a per-item difficulty/uncertainty signal wired into `compute_directive`.

### 18.10 Prediction-plugin per-item signal — investigated, REJECTED (2026-09-10, read-only)

§18.9 named the prediction plugin as the leading candidate for a per-item difficulty signal.
Investigated read-only on michelle's live graph; it is per-query (`predict(action)`), enabled,
cheap (~50–250ms adaptive coarse→deep, causal-edge-filtered), and her graph has causal edges
(causes 268 / prevents 58 / triggers 40). BUT a validation run — `predict()` on a per-tier
sample of the R1 v2 tasks — shows its ambiguity/confidence does **NOT track task difficulty**:

| tier | mean outcome-confidence (lower=ambiguous) | deep-scans/n |
|---|---|---|
| easy | 0.074 | 2/3 |
| medium | 0.000 | 3/3 |
| hard | 0.083 | 1/3 |

Confidence is uniformly near-zero and non-monotone (medium lowest, hard highest); deep-scan
frequency is INVERSE to difficulty. Cause: `predict()` forecasts ACTION OUTCOMES via
causal-forward activation, but QA queries all seed into the same dense "Spwig platform" cluster
→ the ambiguity reflects graph-neighbourhood branchiness, not the query's reasoning demand.
**⇒ prediction-plugin ambiguity is NOT the per-item difficulty signal; wiring it into
`compute_directive` would inject noise.** Rejected before any wiring (read-only scoping win).

**Where this leaves the per-item signal search.** None of michelle's existing self-model
machinery represents per-query reasoning-demand: competence is domain-level+uniform (§18.9),
drive uncertainty is ambient (§18.8), prediction ambiguity is neighbourhood-branchiness (here),
and graph topology is dominated by the one dense Spwig cluster (all queries seed alike). The
signal R1 showed matters (per-task difficulty) is simply not in the current representation.
Remaining candidates, in rough order of promise:
1. **Query-RESPONSIVE uncertainty from the drive/concern system** once the founder's drive fix
   lands — IF hard/contradictory queries then raise coherence/uncertainty concerns at answer
   time (testable post-fix; today uncertainty is ambient, not query-driven).
2. A **learned difficulty predictor** (features of the query/retrieval; new machinery).
3. An **LLM difficulty self-assessment** — but that is a NARRATED/prompt signal, which the
   whole program is designed to avoid (the point is non-narrated causal control), so it only
   fits as a coarse gate, not the self-state controller.
Recommendation: the per-item signal hunt is blocked behind the drive fix (candidate 1 is the
only one that fits the program's "non-narrated self-state" thesis without new learned
machinery). Hold controller-signal wiring; re-open when drives produce query-responsive
uncertainty. The reasoning-effort payoff (R1 v2) is real; the open problem is that michelle's
self-model doesn't yet carry a signal that PREDICTS it per-item.
