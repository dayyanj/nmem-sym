"""
Central configuration for nmem-sym.

Infrastructure settings are env-var driven with no hardcoded defaults.
Edge types ship with a generic set; callers extend with domain-specific types.
"""
import os

# Database — must be set by caller or env
DB_DSN = os.environ.get("NMEM_SYM_DB_DSN")

# vLLM backends for triple extraction (round-robin)
# Discovers all NMEM_SYM_VLLM_0, NMEM_SYM_VLLM_1, ... env vars dynamically.
def _discover_backends() -> list[str]:
    backends = []
    i = 0
    while True:
        url = os.environ.get(f"NMEM_SYM_VLLM_{i}")
        if url is None:
            break
        backends.append(url)
        i += 1
    return backends

VLLM_BACKENDS = _discover_backends()
VLLM_MODEL = os.environ.get("NMEM_SYM_VLLM_MODEL", "")

# Embedding
EMBED_MODEL = os.environ.get(
    "NMEM_SYM_EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
EMBED_DIMENSIONS = 384

# Activation engine defaults
MAX_ACTIVATED_NODES = 50
MAX_HOPS = 3
TIMEOUT_MS = 100
DECAY_FACTOR = 0.6
SEED_TOP_K = 10
MIN_SEED_SIMILARITY = 0.05

# Activation trace persistence
# When enabled, graph.activate() attaches a TraceCollector observer to the
# spreading-activation run, then writes the full trace (path diversity, dead
# ends, edge contributions, per-node margins) into activation_traces. Inserts
# are fire-and-forget so activate() latency is unaffected. Procedural memory,
# interoception, and the self-model all read from this table — without
# persistence they silently produce no output. See docs/activation-traces-not-persisted.md.
TRACE_PERSIST_ENABLED = os.environ.get("NMEM_SYM_TRACE_PERSIST", "1") == "1"
TRACE_SAMPLE_RATE = float(os.environ.get("NMEM_SYM_TRACE_SAMPLE_RATE", "1.0"))

# Entity resolution
MERGE_THRESHOLD = 0.90
ALIAS_THRESHOLD = 0.80

# Plasticity (LTP/LTD)
LTP_INCREMENT = 0.1           # ltp_score increase per useful report
LTD_INCREMENT = 0.05          # ltd_score increase per unused report
MYELINATION_THRESHOLD = 0.8   # ltp_score to set myelinated=TRUE
LTD_WEIGHT_FLOOR = 0.05      # minimum edge weight after LTD decay
HEBBIAN_MIN_COACTIVATIONS = 3 # co-activation count before shortcut creation
RECORD_TRAVERSALS = True      # toggle traversal bookkeeping

# Exploration activation overrides (for dreamstate deep traversal)
EXPLORATION_MAX_HOPS = 5
EXPLORATION_DECAY_FACTOR = 0.8
EXPLORATION_MAX_NODES = 100
EXPLORATION_TIMEOUT_MS = 10_000
EXPLORATION_THRESHOLD_SCALE = 0.5

# Dreamstate cycle
DREAMSTATE_INTERVAL_HOURS = 8
DREAMSTATE_HOUR_UTC = 3
DREAMSTATE_MAX_SESSION_CYCLES = 10
DREAMSTATE_CONVERGENCE_THRESHOLD = 1
DREAMSTATE_EMPTY_CYCLE_PATIENCE = 5
DREAMSTATE_SALIENCE_DECAY_FACTOR = 0.9
DREAMSTATE_SALIENCE_FLOOR = 0.1
DREAMSTATE_SALIENCE_STALE_DAYS = 30
DREAMSTATE_HOLE_MIN_SIMILARITY = 0.5
DREAMSTATE_HOLE_SAMPLE_MULTIPLIER = 3

# Hypothesis generation
HYPOTHESIS_MIN_HOPS = 2           # minimum path length to consider
HYPOTHESIS_MIN_NOVELTY = 0.3      # stage 2 filter threshold
HYPOTHESIS_MIN_PLAUSIBILITY = 0.5 # stage 3 minimum to store
HYPOTHESIS_MAX_PER_ACTIVATION = 10 # cap hypotheses per activate() call
HYPOTHESIS_AUTO_GENERATE = False  # opt-in: generate on every activate()

# Prediction plugin
PREDICTION_MAX_HOPS = 4
PREDICTION_DECAY_FACTOR = 0.7
PREDICTION_MAX_NODES = 30
PREDICTION_TIMEOUT_MS = 200
PREDICTION_THRESHOLD_SCALE = 0.7
PREDICTION_MIN_CONFIDENCE_TO_STORE = 0.1
PREDICTION_UNCERTAIN_THRESHOLD = 0.3
PREDICTION_DREAMSTATE_ENABLED = True
PREDICTION_MAX_RECENT_ACTIONS = 10
PREDICTION_ACTION_LOOKBACK_HOURS = 24
PREDICTION_GROUNDING_LOOKBACK_HOURS = 48

# Adaptive depth (coarse-to-detailed planning)
PREDICTION_ADAPTIVE_DEPTH = True
PREDICTION_COARSE_MAX_HOPS = 2
PREDICTION_COARSE_MAX_NODES = 15
PREDICTION_COARSE_TIMEOUT_MS = 100
PREDICTION_AMBIGUITY_THRESHOLD = 0.5   # uncertain/total ratio triggering deep scan
PREDICTION_RISK_TRIGGERS_DEEP = True   # any risk in coarse scan → automatic deep

# Cross-turn deliberation
PREDICTION_DELIBERATION_TTL_HOURS = 72

# Unexperienced state exploration (counterfactual imagination)
PREDICTION_IMAGINE_LIMIT = 5
PREDICTION_IMAGINE_MIN_CAUSAL_EDGES = 2
PREDICTION_IMAGINE_MAX_ACTIVATION_COUNT = 3

# Causal reasoning (LLM-mediated)
PREDICTION_LLM_REASONING_ENABLED = os.environ.get("NMEM_SYM_PREDICTION_LLM_REASONING", "0") == "1"
PREDICTION_LLM_REASONING_THRESHOLD = float(os.environ.get("NMEM_SYM_PREDICTION_LLM_REASONING_THRESHOLD", "0.5"))
PREDICTION_LLM_REASONING_TIMEOUT_MS = int(os.environ.get("NMEM_SYM_PREDICTION_LLM_REASONING_TIMEOUT_MS", "5000"))
PREDICTION_CONFOUNDER_DETECTION = os.environ.get("NMEM_SYM_PREDICTION_CONFOUNDER_DETECTION", "1") == "1"

# Cosine similarity threshold for prediction outcome grounding. _dreamstate_ground
# searches nmem_long_term_memory for entries whose embedding similarity to the
# predicted outcome label exceeds this threshold. 0.7 (the original hardcoded
# value) is conservative — outcomes phrased differently may not match. Lower to
# ~0.6 if grounding rates are too low in your domain.
PREDICTION_GROUNDING_SIMILARITY = float(os.environ.get("NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY", "0.7"))

# ── Sensory context injection ────────────────────────────────
# When set, nmem-sym can enrich symbol node activations with
# sensory descriptions (what a concept looks/sounds like).
# Points to the nmem-sym-sensor database.
SENSORY_DB_DSN = os.environ.get("NMEM_SYM_SENSORY_DB_DSN")

# Enable sensory context injection during activation.
# Only works when SENSORY_DB_DSN is set.
SENSORY_CONTEXT_ENABLED = os.environ.get("NMEM_SYM_SENSORY_CONTEXT", "0") == "1"

# ── Drive system (intrinsic motivation) ──────────────────────
# Replaces scheduled triggers with homeostatic pressure accumulation.
# When enabled, dreamstate/exploration/consolidation run based on
# internal state rather than timers.
DRIVES_ENABLED = os.environ.get("NMEM_SYM_DRIVES_ENABLED", "0") == "1"

# Communication drive: intrinsic motivation to express grounded concepts
# Only meaningful when nmem-sym-sensor is connected and has learned sound units.
# Disabled by default — enable when sensory system has enough grounded vocabulary.
COMMUNICATION_DRIVE_ENABLED = os.environ.get("NMEM_SYM_COMMUNICATION_DRIVE", "0") == "1"

# ── Schema induction ─────────────────────────────────────────
# Discovers recurring edge patterns and promotes them to abstract templates.
SCHEMAS_ENABLED = os.environ.get("NMEM_SYM_SCHEMAS_ENABLED", "0") == "1"
SCHEMA_MIN_INSTANCES = int(os.environ.get("NMEM_SYM_SCHEMA_MIN_INSTANCES", "5"))
SCHEMA_MIN_CONFIDENCE = float(os.environ.get("NMEM_SYM_SCHEMA_MIN_CONFIDENCE", "0.3"))
SCHEMA_MAX_PATTERN_LENGTH = int(os.environ.get("NMEM_SYM_SCHEMA_MAX_PATTERN_LENGTH", "5"))
SCHEMA_MAX_PATTERNS_PER_CYCLE = int(os.environ.get("NMEM_SYM_SCHEMA_MAX_PATTERNS_PER_CYCLE", "20"))

# ── Analogy engine ───────────────────────────────────────────
# Finds structurally similar subgraphs across disjoint graph regions.
ANALOGY_ENABLED = os.environ.get("NMEM_SYM_ANALOGY_ENABLED", "0") == "1"
ANALOGY_MIN_SCORE = float(os.environ.get("NMEM_SYM_ANALOGY_MIN_SCORE", "0.6"))
ANALOGY_MAX_PER_CYCLE = int(os.environ.get("NMEM_SYM_ANALOGY_MAX_PER_CYCLE", "10"))
ANALOGY_STRUCTURAL_WEIGHT = 0.4
ANALOGY_SEMANTIC_WEIGHT = 0.4
ANALOGY_WEIGHT_WEIGHT = 0.2

# ── Self-model (cognitive self-observation) ──────────────────
# The system observes its own behavior and builds a persistent capability
# model. Self-model nodes live in the same symbol graph using the same
# activation, plasticity, and dreamstate infrastructure.
SELF_MODEL_ENABLED = os.environ.get("NMEM_SYM_SELF_MODEL_ENABLED", "0") == "1"
SELF_MODEL_MIN_EVIDENCE = int(os.environ.get("NMEM_SYM_SELF_MODEL_MIN_EVIDENCE", "5"))
SELF_MODEL_OBSERVATION_PROMOTION_COUNT = int(os.environ.get("NMEM_SYM_SELF_MODEL_PROMOTE_COUNT", "3"))
SELF_MODEL_CAPABILITY_THRESHOLD = float(os.environ.get("NMEM_SYM_SELF_MODEL_CAPABILITY_THRESHOLD", "0.7"))
SELF_MODEL_LIMITATION_THRESHOLD = float(os.environ.get("NMEM_SYM_SELF_MODEL_LIMITATION_THRESHOLD", "0.3"))
SELF_MODEL_TREND_WINDOW = int(os.environ.get("NMEM_SYM_SELF_MODEL_TREND_WINDOW", "5"))
# No hard caps — self-model nodes follow the same organic decay/reinforcement
# as world-knowledge. Old self-assessments fade via salience decay but remain
# queryable (like human memories of past self).

# Deep metacognitive capabilities (each independently opt-in):
SELF_MODEL_PATH_OBSERVATION = os.environ.get("NMEM_SYM_SELF_MODEL_PATH_OBSERVATION", "0") == "1"
SELF_MODEL_SOMATIC_MARKERS = os.environ.get("NMEM_SYM_SELF_MODEL_SOMATIC_MARKERS", "0") == "1"
SELF_MODEL_GAP_AWARENESS = os.environ.get("NMEM_SYM_SELF_MODEL_GAP_AWARENESS", "0") == "1"
SELF_MODEL_ATTENTION_PATTERNS = os.environ.get("NMEM_SYM_SELF_MODEL_ATTENTION_PATTERNS", "0") == "1"
SELF_MODEL_AGENT_PERCEPTION = os.environ.get("NMEM_SYM_SELF_MODEL_AGENT_PERCEPTION", "0") == "1"
SELF_MODEL_COUNTERFACTUAL = os.environ.get("NMEM_SYM_SELF_MODEL_COUNTERFACTUAL", "0") == "1"
SELF_MODEL_CAUSAL_SELF = os.environ.get("NMEM_SYM_SELF_MODEL_CAUSAL_SELF", "0") == "1"

# ── Procedural memory ─────────────────────────────────────
# Observes successful multi-step reasoning patterns and compiles
# them into reusable procedures (like SOAR's chunking).
PROCEDURES_ENABLED = os.environ.get("NMEM_SYM_PROCEDURES_ENABLED", "0") == "1"
PROCEDURE_MIN_INSTANCES = int(os.environ.get("NMEM_SYM_PROCEDURE_MIN_INSTANCES", "3"))
PROCEDURE_MIN_CONFIDENCE = float(os.environ.get("NMEM_SYM_PROCEDURE_MIN_CONFIDENCE", "0.3"))
PROCEDURE_MAX_PER_CYCLE = int(os.environ.get("NMEM_SYM_PROCEDURE_MAX_PER_CYCLE", "10"))
PROCEDURE_TRACE_LOOKBACK_HOURS = int(os.environ.get("NMEM_SYM_PROCEDURE_TRACE_LOOKBACK_HOURS", "48"))
PROCEDURE_SIMILARITY_THRESHOLD = float(os.environ.get("NMEM_SYM_PROCEDURE_SIMILARITY_THRESHOLD", "0.5"))
PROCEDURE_LLM_ENRICHMENT = os.environ.get("NMEM_SYM_PROCEDURE_LLM_ENRICHMENT", "0") == "1"
PROCEDURE_LLM_TIMEOUT_MS = int(os.environ.get("NMEM_SYM_PROCEDURE_LLM_TIMEOUT_MS", "5000"))
PROCEDURE_MAX_DEPTH = int(os.environ.get("NMEM_SYM_PROCEDURE_MAX_DEPTH", "3"))
PROCEDURE_COVERAGE_GAP_MIN_EDGES = int(os.environ.get("NMEM_SYM_PROCEDURE_COVERAGE_GAP_MIN_EDGES", "5"))

# ── Temporal awareness ────────────────────────────────────
# Makes time a first-class pressure source. The system notices
# silence, overdue predictions, stale knowledge, and processing
# backlogs — the absence of events over time is itself a signal.
TEMPORAL_AWARENESS_ENABLED = os.environ.get("NMEM_SYM_TEMPORAL_AWARENESS_ENABLED", "0") == "1"
TEMPORAL_CHECK_INTERVAL_S = float(os.environ.get("NMEM_SYM_TEMPORAL_CHECK_INTERVAL_S", "30"))
TEMPORAL_SILENCE_WINDOW_S = float(os.environ.get("NMEM_SYM_TEMPORAL_SILENCE_WINDOW_S", "300"))
TEMPORAL_SILENCE_THRESHOLD = float(os.environ.get("NMEM_SYM_TEMPORAL_SILENCE_THRESHOLD", "0.5"))
TEMPORAL_STALENESS_HOURS = int(os.environ.get("NMEM_SYM_TEMPORAL_STALENESS_HOURS", "48"))
TEMPORAL_STALENESS_MIN_GROUNDEDNESS = int(os.environ.get("NMEM_SYM_TEMPORAL_STALENESS_MIN_GROUNDEDNESS", "3"))
TEMPORAL_BACKLOG_PRESSURE_PER_ENTRY = float(os.environ.get("NMEM_SYM_TEMPORAL_BACKLOG_PRESSURE", "0.01"))
TEMPORAL_PREDICTION_DEADLINE_FACTOR = float(os.environ.get("NMEM_SYM_TEMPORAL_PREDICTION_DEADLINE_FACTOR", "2.0"))

# ── Goal-directed reasoning ──────────────────────────────
# Decomposes objectives into sub-goals using the graph, tracks
# progress, detects impasses (like SOAR), and resolves them.
# Goals are the planning layer between drives ("why") and
# procedures ("how").
GOALS_ENABLED = os.environ.get("NMEM_SYM_GOALS_ENABLED", "0") == "1"
GOAL_MAX_DEPTH = int(os.environ.get("NMEM_SYM_GOAL_MAX_DEPTH", "4"))
GOAL_IMPASSE_THRESHOLD = int(os.environ.get("NMEM_SYM_GOAL_IMPASSE_THRESHOLD", "3"))
GOAL_PRIORITY_ABANDON_THRESHOLD = float(os.environ.get("NMEM_SYM_GOAL_PRIORITY_ABANDON_THRESHOLD", "0.2"))
GOAL_MAX_SUB_GOALS = int(os.environ.get("NMEM_SYM_GOAL_MAX_SUB_GOALS", "6"))
GOAL_DECOMPOSITION_MIN_SIMILARITY = float(os.environ.get("NMEM_SYM_GOAL_DECOMP_MIN_SIMILARITY", "0.4"))

# ── Emotional architecture ─────────────────────────────────
# Synthesizes internal signals (drives, self-model, somatic markers) into
# continuous affective state, constructs emotional categories, and modulates
# processing parameters. No LLM calls — pure arithmetic.
# Requires DRIVES_ENABLED=1 (emotion needs drives as its primary input).
EMOTION_ENABLED = os.environ.get("NMEM_SYM_EMOTION_ENABLED", "0") == "1"
EMOTION_AROUSAL_WEIGHT_DRIVES = float(os.environ.get("NMEM_SYM_EMOTION_AROUSAL_WEIGHT_DRIVES", "0.3"))
EMOTION_AROUSAL_WEIGHT_ERRORS = float(os.environ.get("NMEM_SYM_EMOTION_AROUSAL_WEIGHT_ERRORS", "0.2"))
EMOTION_AROUSAL_WEIGHT_DEAD_ENDS = float(os.environ.get("NMEM_SYM_EMOTION_AROUSAL_WEIGHT_DEAD_ENDS", "0.15"))
EMOTION_AROUSAL_WEIGHT_INSTABILITY = float(os.environ.get("NMEM_SYM_EMOTION_AROUSAL_WEIGHT_INSTABILITY", "0.35"))
EMOTION_INERTIA = float(os.environ.get("NMEM_SYM_EMOTION_INERTIA", "0.8"))
EMOTION_REGULATION_LEARNING = os.environ.get("NMEM_SYM_EMOTION_REGULATION_LEARNING", "1") == "1"
EMOTION_STATE_HISTORY_LIMIT = int(os.environ.get("NMEM_SYM_EMOTION_STATE_HISTORY", "1000"))

# ── Edge types ──────────────────────────────────────────────
# Generic types that apply to any domain.
DEFAULT_EDGE_TYPES: frozenset[str] = frozenset({
    # Temporal
    "temporal_before", "temporal_after", "concurrent_with",
    "supersedes", "preceded_by",
    # Structural
    "instance_of", "part_of", "subtype_of", "related_to",
    "correlates_with", "contradicts",
    # Agent / observation
    "observed_by", "reported_by", "confirmed_by", "disputed_by",
    # Causal
    "causes", "prevents", "increases_risk", "decreases_risk",
    "triggers", "resolves",
    # Self-model (cognitive self-observation)
    "self_observes", "self_promoted_to",
    "self_capable_of", "self_limited_by", "self_learned_from",
    "self_improves_at", "self_degrades_at",
    "self_uncertain_of", "self_covers",
    # Procedural memory / goal-directed reasoning
    "compiled_from", "applies_to", "achieves",
    "sub_goal_of", "resolves_goal", "triggers_goal",
})
