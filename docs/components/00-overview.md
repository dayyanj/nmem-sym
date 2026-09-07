# nmem-sym: System Overview

Symbolic cognition layer for the nmem cognitive stack. Extracts a typed knowledge graph from memory entries and uses spreading activation to surface connections the LLM would not find from unstructured context alone.

## System Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                        Agent / Application                           │
└──────────────────────────┬───────────────────────────────────────────┘
                           │
             ┌─────────────┼──────────────┐
             ▼             ▼              ▼
       ┌──────────┐  ┌──────────┐  ┌───────────────────────────────────┐
       │   LLM    │  │   nmem   │  │            nmem-sym                │
       │          │  │ (memory) │  │                                    │
       │ Layer 1  │  │ Layer 2  │  │  CORE                  Layer 3    │
       │          │  │          │  │  ┌────────────────────────────┐    │
       │          │  │          │◄─┤  │ extract → graph → activate │    │
       │          │  │          │  │  │ cluster    plasticity       │    │
       │          │  │          │──►  └────────────────────────────┘    │
       │          │  │          │  │                                    │
       │          │  │          │  │  REASONING                        │
       │          │  │          │  │  ┌────────────────────────────┐    │
       │          │  │          │  │  │ prediction   hypothesis    │    │
       │          │  │          │  │  │ procedures   schemas       │    │
       │          │  │          │  │  │ analogy      goals         │    │
       │          │  │          │  │  └────────────────────────────┘    │
       │          │  │          │  │                                    │
       │          │  │          │  │  AUTONOMOUS                       │
       │          │  │          │  │  ┌────────────────────────────┐    │
       │          │  │          │  │  │ dreamstate   drives        │    │
       │          │  │          │  │  │ self-model   emotion       │    │
       │          │  │          │  │  │ temporal     regulation    │    │
       │          │  │          │  │  └────────────────────────────┘    │
       │          │  │          │  │                                    │
       └──────────┘  └──────────┘  └──────────────┬────────────────────┘
                                                  │
                                        symbol↔sensory bridge
                                                  │
                                   ┌──────────────▼────────────────────┐
                                   │        nmem-sym-sensor            │
                                   │    (sensory perception)           │
                                   │                                   │
                                   │  vision, audio, language,         │
                                   │  speech, recognition              │
                                   └───────────────────────────────────┘
```

## Component Documents

0. [Nodes and Edges](00-nodes-and-edges.md) -- what the graph holds: node types, fields, edge dynamics, how they're created
1. [Activation Engine](01-activation-engine.md) -- spreading activation, seed selection, threshold gating, somatic markers
2. [Symbol Bridge](02-symbol-bridge.md) -- nmem adapter, extraction, clustering, search augmentation, sensory context
3. [Plasticity](03-plasticity.md) -- LTP/LTD, myelination, Hebbian shortcuts, somatic markers
4. [Dreamstate](04-dreamstate.md) -- autonomous exploration, hypothesis generation, structural holes, salience decay
5. [Prediction](05-prediction.md) -- causal-forward activation, do-operator, adaptive depth, deliberation
6. [Drives](06-drives.md) -- homeostatic motivation, event-pressure mapping, winner-take-all arbiter
7. [Schema Induction & Analogy](07-schema-analogy.md) -- recurring pattern discovery, cross-domain parallels
8. [Procedural Memory](08-procedural-memory.md) -- procedure compilation, composability, coverage gaps
9. [Self-Model](09-self-model.md) -- capability tracking, dead-end analysis, activation traces
10. [Emotional Architecture](10-emotional-architecture.md) -- interoception, appraisal, regulation
11. [Goals](11-goals.md) -- goal decomposition, impasse detection, sub-goal tracking
12. [Temporal Awareness](12-temporal-awareness.md) -- silence detection, staleness, prediction deadlines
13. [nmem-sym-sensor Integration](13-sensor-integration.md) -- bidirectional sensory grounding, communication drive

## Key Principles

- **No classification** -- the graph emerges from LLM-extracted triples, not labelled training data
- **Spreading activation** -- neural-inspired traversal with threshold gating, not keyword matching
- **Self-improving** -- confirmed predictions strengthen paths (LTP), refuted ones weaken them (LTD)
- **Drive-based autonomy** -- homeostatic pressure replaces scheduled timers; the system acts when it needs to
- **One level of meta-cognition** -- the self-model observes the system, but nothing observes the observer
- **Fail-open** -- every optional subsystem degrades gracefully; bridge failures never propagate
- **Domain-agnostic** -- supply your own edge types and domain hint for any domain
- **All optional** -- every subsystem beyond core graph + activation is opt-in via environment variables

## Optional Subsystems

| Feature | Env Var | Default | Purpose |
|---------|---------|---------|---------|
| Drives | `NMEM_SYM_DRIVES_ENABLED` | 0 | Homeostatic motivation |
| Emotion | `NMEM_SYM_EMOTION_ENABLED` | 0 | Affective state + regulation |
| Self-Model | `NMEM_SYM_SELF_MODEL_ENABLED` | 0 | Capability/limitation tracking |
| Schemas | `NMEM_SYM_SCHEMAS_ENABLED` | 0 | Abstract pattern discovery |
| Analogy | `NMEM_SYM_ANALOGY_ENABLED` | 0 | Cross-domain parallels |
| Procedures | `NMEM_SYM_PROCEDURES_ENABLED` | 0 | Procedural memory compilation |
| Temporal | `NMEM_SYM_TEMPORAL_AWARENESS_ENABLED` | 0 | Time as pressure source |
| Goals | `NMEM_SYM_GOALS_ENABLED` | 0 | Goal decomposition/tracking |
| Viz Events | `NMEM_SYM_VIZ_ENABLED` | 0 | Real-time event emission |
| Sensory Context | `NMEM_SYM_SENSORY_CONTEXT_ENABLED` | 0 | Grounding from sensor DB |
