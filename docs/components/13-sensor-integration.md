# nmem-sym-sensor Integration

Bidirectional connection between symbolic cognition (nmem-sym) and sensory perception (nmem-sym-sensor). Sensory observations ground abstract symbols; symbolic knowledge guides perception. The two systems can operate independently -- integration is opt-in.

## Modules

| Module | Purpose |
|--------|---------|
| `sensory_context.py` (nmem-sym) | Read-only query to sensory DB for grounded concept descriptions. Zero coupling: no imports from sensor, direct SQL queries only |
| `sensory_bridge.py` (nmem-sym-sensor) | Bidirectional bridge: symbol -> sensory expectations (top-down) + sensory -> symbol events with drive pressure (bottom-up) |
| `bridge.py` (nmem-sym-sensor) | One-way grounding: sensory clusters -> symbol nodes via label matching and temporal co-occurrence |

## Bidirectional Flow

```
                nmem-sym (symbolic cognition)
                    |              ^
                    |              |
        symbol_to_sensory    create_sensory_events
        _expectations()      feed_events_to_drives()
                    |              |
                    v              |
                nmem-sym-sensor (perception)


TOP-DOWN (symbol -> sensory):
    nmem-sym activates "cup" concept
        → generate sensory expectations: cylinder + handle clusters
        → sensory system looks for matching visual patterns
        → if found: prediction confirmed → LTP
        → if not found: prediction refuted → LTD

BOTTOM-UP (sensory -> symbol):
    Sensory system detects surprise / novel objects / prediction outcomes
        → creates SymbolEvent objects
        → feeds drive pressure deltas to nmem-sym
        → drives respond: uncertainty, coherence, novelty, integration, communication
```

## Drive Pressure Events (from sensor)

| Sensory Event | Drive Effects |
|---------------|-------------|
| prediction.confirmed | uncertainty -0.03, coherence -0.02 |
| prediction.refuted | uncertainty +0.05, coherence +0.03 |
| anomaly.detected (surprise > 0.7) | uncertainty +0.15, novelty -0.05 |
| sensory.novel_objects | novelty -0.02, integration +0.03 |
| grounding.new | integration -0.05, communication +0.05 |
| recognition.known_object | communication +0.1 |
| communication.success | communication -0.3 |

## Communication Drive

Lives in nmem-sym's drive system but only activates when sensor is present (`NMEM_SYM_COMMUNICATION_DRIVE_ENABLED=1`):
- Builds pressure when the system sees something it knows the name of
- Fires intent to speak when pressure exceeds threshold (0.8)
- Satisfied by successful speech production via nmem-sym-sensor's vocal tract
- Does not affect nmem-sym when sensor is not present

## Sensory Context Injection

When `NMEM_SYM_SENSORY_CONTEXT_ENABLED=1`, activated symbol nodes are enriched with sensory descriptions:

```python
result = await graph.activate("cup")
context = graph.format_context(result)
enriched = await graph.enrich_with_sensory(context, result)
# enriched now includes: "cup looks like: cylinder shape, ceramic texture, handle attached"
```

Implementation: `sensory_context.py` queries the sensory DB directly (separate `SENSORY_DB_DSN`), fetches grounded cluster members with roles, and formats as markdown. Returns None silently if unavailable.

## Grounding Pipeline (in nmem-sym-sensor)

```
word_visual_cooccurrences (accumulated over many videos)
    |
    v
ground_from_statistics() -- IDF-weighted scoring
    |
    ├── dominance = count / total_count_for_node
    ├── IDF = log(total_nodes / word_spread)
    └── score = dominance * IDF
    |
    v
Cluster grounding:
    score > threshold → grounded_label assigned
    confidence = min(0.85, score)
    status = 'confident' | 'speculative'
```

## Links to Other Components

### In nmem-sym:
- **api.py** (SymbolGraph): `enrich_with_sensory()` method for optional sensory enrichment
- **drives.py** (Drives): integration drive fires `ground_sensory` intent; communication drive optional
- **bridge.py** (Bridge): sensor events flow through `feed_event()` to drives

### In nmem-sym-sensor:
- **sensory_bridge.py**: bidirectional bridge implementation
- **sensory_prediction.py**: symbolic predictions verified against sensory observations
- **surprise.py**: high surprise generates anomaly events sent to nmem-sym drives
- **sensory_dreamstate.py**: registered as post-dreamstate hook in nmem-sym
- **vocal_tract.py**: communication drive intent triggers speech production

## Key Config

```
NMEM_SYM_SENSORY_CONTEXT_ENABLED = 0|1
SENSORY_DB_DSN = (separate sensory database connection)
NMEM_SYM_COMMUNICATION_DRIVE_ENABLED = 0|1
```
