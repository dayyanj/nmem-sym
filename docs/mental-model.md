# How nmem-sym Works: A Mental Model

A guide to understanding associative reasoning — the companion to [nmem's memory system](https://github.com/dayyanj/nmem/blob/main/docs/mental-model.md). Read that first if you haven't.

## Where the Notebook Falls Short

Our consultant has been at the company for months. Her notebook system works brilliantly — she remembers clients, policies, patterns, and lessons. But one day, a case stumps her.

Client Tom was given Approach A for Problem X. It should have improved Metric 3, but Metric 3 is flat. Meanwhile, Metric 5 improved out of nowhere — Approach A doesn't even target Metric 5.

She checks her notes. All the facts are there:
- Tom was given Approach A (journal entry, day 15)
- Metric 3 hasn't improved (observation, day 30)
- Metric 5 improved unexpectedly (observation, day 30)
- Approach A targets Metric 3, not Metric 5 (long-term memory)

The notebook tells her *what* happened. It doesn't tell her *why*.

She could stare at her notes all day. The answer isn't in any single entry — it's in the **connections between entries** that nobody has written down yet.

## The Cork Board

So she gets a cork board. She pins a card for every concept she knows about: problems, approaches, metrics, clients, causes, effects. Then she starts connecting them with coloured string.

```
    [Approach A] ──targets──→ [Metric 3]
         │                        │
         │ expected:              │ status:
         │ improvement            │ FLAT (unexpected!)
         │                        │
         │                   [Client Tom]
         │                        │
         │                        │ also has?
         │                        ↓
         │              ┌──[Problem Y]──┐
         │              │    (hidden)    │
         │              │               │
         │    blocks    │   resolves    │
         │    Approach  │   as side     │
         │    A's effect│   effect      │
         │              │               │
         ↓              ↓               ↓
    [Metric 3]     [Approach A]    [Metric 5]
    still flat!    being blocked   improved!
                   by Problem Y    by Problem Y
```

The cork board reveals something the notebook never could: **Tom might have two problems, not one**. Problem Y, running silently underneath, is blocking Approach A from fixing Metric 3 — while simultaneously improving Metric 5 through a completely different pathway.

No single note in the notebook contained this insight. It emerged from **traversing connections** between notes.

## How the Cork Board Works

### Pins and strings

Every concept is a **pin** (node) on the board. Every relationship is a **string** (edge) connecting two pins, labelled with the type of connection:

```
[Approach A] ──targets──→ [Metric 3]
[Problem X]  ──causes──→  [Metric 3 decline]
[Client Tom] ──assigned──→ [Approach A]
[Problem Y]  ──blocks──→  [Approach A pathway]
[Problem Y]  ──resolves──→ [Metric 5]  (side effect)
```

Strings have types — "targets", "causes", "blocks", "resolves" — because the *kind* of connection matters. "Approach A *targets* Metric 3" and "Problem Y *blocks* Approach A" are very different relationships, and the cork board keeps them distinct.

### Not everything lights up

Here's the critical difference between a useful cork board and a tangled mess: **most pins stay dark**.

When the consultant is thinking about Client Tom, she doesn't activate every pin on the board. She activates [Client Tom], which lights up his immediate connections: [Approach A], [Problem X], [Metric 3]. Then those light up *their* connections, but only if the signal is strong enough.

[Metric 3] connects to hundreds of other clients who also track that metric. But the consultant isn't thinking about those clients right now — the signal isn't strong enough to jump to them. Only the connections relevant to Tom's specific situation light up.

This is **threshold-based activation** — the cork board equivalent of the brain's rule that neurons only fire when accumulated input exceeds a threshold.

```
    Strong signal                    Weak signal
    (lights up)                      (stays dark)
         │                                │
    [Client Tom]                    [Client Alice]
    ──→ [Approach A] ✓              ──→ also uses
    ──→ [Problem X]  ✓                  [Approach A]
    ──→ [Metric 3]   ✓                  but not relevant
                                         right now
```

### Practice makes paths stronger

Some strings on the board get used constantly. The connection between a common problem and its standard approach is thick and obvious — practically a highway. The consultant follows it without thinking.

Other strings are thin and faded. A connection she made once during a late-night review that turned out to be useful but rarely comes up. It's still there, but it takes a stronger signal to activate.

When a path gets followed and produces a useful result, the string gets **thicker** (Long-Term Potentiation). When a string is never followed, it **fades** (Long-Term Depression). The cork board self-organises over time — frequently useful connections become fast lanes, unused ones fade to the background.

### The Robert Redford moment

You're watching a film. The lead actor looks familiar. You know you know them. "Older actor... Sundance... blonde in the 70s... worked with Newman..." The name won't come.

Two days later, completely out of context, you blurt out "Robert Redford."

What happened? Your brain didn't search harder — it **traversed an associative path** that took time because the connections were indirect. "Sundance" → "film festival" → "independent film" → "founded by..." → "Redford."

The cork board does this too. Faded strings don't get deleted — they go in a drawer (the **archive**). They're still there, reachable through deep traversal. When a signal is strong enough, it can follow archived connections and resurface knowledge that seemed forgotten. The answer was always there; the retrieval path was just indirect.

### Hard limits

Even with threshold gating, the cork board needs boundaries:

- **50 pins maximum** per query. Once 50 pins have lit up, traversal stops.
- **3 hops of string**. Beyond 3 connections, paths are almost always noise.
- **100ms time limit**. The cork board is for quick insight, not deep meditation. If time runs out, return whatever has lit up so far.

These limits mean the worst case is always predictable. The board can have millions of pins without affecting how fast a specific query resolves.

## Three Layers, Not Two

The consultant now has three distinct capabilities, each independently valuable:

```
    ┌─────────────────────────────────────────────┐
    │              The Consultant                   │
    │                                               │
    │  ┌──────────┐  ┌──────────┐  ┌────────────┐ │
    │  │ Training  │  │ Notebook │  │ Cork Board  │ │
    │  │  (LLM)   │  │  (nmem)  │  │ (nmem-sym) │ │
    │  │          │  │          │  │            │ │
    │  │ General  │  │ What     │  │ Why things │ │
    │  │ knowledge│  │ happened │  │ connect    │ │
    │  └──────────┘  └──────────┘  └────────────┘ │
    │                                               │
    │   Fast,           Grounded,    Speculative,  │
    │   confident       reliable     creative      │
    └─────────────────────────────────────────────┘
```

### The trust gradient

Each layer is more careful than the last:

| Layer | Analogy | How it thinks | Trust level |
|-------|---------|--------------|-------------|
| **LLM** | Training | "Textbooks say X" | Confidently wrong sometimes |
| **nmem** | Notebook | "I recorded X on Tuesday" | Grounded in evidence |
| **nmem-sym** | Cork board | "X might connect to Y because..." | Honestly speculative |

The LLM blurts out answers. The notebook checks them against records. The cork board proposes new connections — but always with a question mark, never presenting a hypothesis as fact.

This is what makes nmem-sym different from a system that just guesses: it **labels its uncertainty**. A hypothesis from the cork board enters the notebook marked as `speculative`. The notebook's belief revision machinery then evaluates: is there evidence for or against? If confirmed, it's promoted. If disputed, it's flagged. If nobody cares, it fades.

## The Four-Step Cycle

Here's how a hard question actually gets resolved:

**1. Observe** (nmem)
The consultant notices something unexpected in her notes. Metric 3 should be improving but isn't. Metric 5 improved without explanation. This triggers a curiosity signal — "something doesn't match."

**2. Recall** (nmem)
She searches her notebook for everything related to Client Tom, Approach A, and the relevant metrics. The facts are retrieved. They're correct. But they don't explain the anomaly.

**3. Traverse** (nmem-sym)
The curiosity signal wakes the cork board. Starting from [Approach A] and [Metric 3], it follows strings: Approach A targets Metric 3 → expected improvement → absent → why? It finds a path through [Problem Y] that explains both anomalies simultaneously.

**4. Ground** (nmem)
The cork board produces a hypothesis: "Client Tom has Problem Y in addition to Problem X, and Problem Y is interfering with Approach A." This hypothesis goes back to the notebook as a speculative entry. The consultant checks her records for supporting evidence — and finds an early assessment note that mentioned a risk factor for Problem Y that nobody followed up on.

Hypothesis confirmed. Speculative becomes observed. Action follows.

```
    Observe → Recall → Traverse → Ground
       │         │         │          │
     (nmem)   (nmem)   (nmem-sym)  (nmem)
       │         │         │          │
    "something  "here    "what if    "yes, there's
     is off"    are the   these      evidence for
                facts"    connect?"  that"
```

## The Cork Board Is Invisible

An important design choice: **the consultant's clients never see the cork board**. They see her conclusions, which are backed by her notebook (grounded evidence). The cork board is behind the scenes — it shapes her thinking but never speaks directly.

If a client asks "how did you figure that out?", she doesn't say "my cork board told me." She says "I noticed an anomaly in the metrics, reviewed the historical records, and found a pattern that suggested a second underlying issue."

This is why nmem-sym operates as an **invisible layer**. The AI agent never knows it exists. It just gets better context from nmem because the cork board has quietly pre-computed relevant connections. The agent's answers improve, but the mechanism is hidden.

One exception exists: **diagnostic mode** — like the consultant explaining her reasoning process to a colleague for peer review. Developers can query the cork board directly for debugging, benchmarking, or forced deep analysis. This isn't part of normal operation; it's for quality assurance.

## What the Cork Board Is Not

**Not a database.** It doesn't store facts — that's the notebook's job. It stores *relationships between* facts.

**Not always right.** It generates hypotheses, not answers. Most hypotheses are wrong. That's expected. The value comes from the occasional connection that nobody would have found by searching.

**Not fast.** Following strings, evaluating paths, checking plausibility — this takes time. Seconds, sometimes minutes. It's not suitable for every query. It activates when curiosity fires, during nightly reviews, or when explicitly invoked for deep analysis.

**Not a replacement for either the LLM or the notebook.** The consultant still needs her training (general knowledge) and her notebooks (specific memories). The cork board makes both more effective by surfacing connections they'd miss on their own.

## Summary

| nmem (Notebook) | nmem-sym (Cork Board) |
|---|---|
| Stores what happened | Connects what happened |
| Fast retrieval | Slow traversal |
| Grounded in evidence | Honestly speculative |
| Always active | Activates on curiosity |
| Answers "what?" | Proposes "why?" and "what if?" |
| Gets better with more data | Gets better with more connections |
| Every agent needs this | Optional — for agents that reason |

The notebook makes the consultant remember. The cork board makes her *think*.
