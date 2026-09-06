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
# find_seed_nodes pulls top_k * SEED_CANDIDATE_MULT nearest neighbours via the
# ANN index (HNSW), then re-ranks that pool by the groundedness-weighted score.
# The composite score can't use the vector index directly, so this candidate
# pool is what keeps seed lookup off a full-table embedding seq scan.
SEED_CANDIDATE_MULT = int(os.environ.get("NMEM_SYM_SEED_CANDIDATE_MULT", "5"))
MIN_SEED_SIMILARITY = 0.05

# Activation trace persistence
# When enabled, graph.activate() attaches a TraceCollector observer to the
# spreading-activation run, then writes the full trace (path diversity, dead
# ends, edge contributions, per-node margins) into activation_traces. Inserts
# are fire-and-forget so activate() latency is unaffected. Procedural memory,
# interoception, and the self-model all read from this table — without
# persistence they silently produce no output. See .dev-notes/activation-traces-not-persisted.md.
TRACE_PERSIST_ENABLED = os.environ.get("NMEM_SYM_TRACE_PERSIST", "1") == "1"
TRACE_SAMPLE_RATE = float(os.environ.get("NMEM_SYM_TRACE_SAMPLE_RATE", "1.0"))

# Entity resolution
MERGE_THRESHOLD = 0.90
ALIAS_THRESHOLD = 0.80
# normalize_label v2 (investigation-dedup-analogy-waste.md, Fix A): unify case,
# separators (_ - /), and whitespace so morphological variants collapse at the
# dedup key — DriveEngine / drive_engine / "Drive engine" all map to one key.
# Digits, '.', '%', '#' are preserved, so distinct IDs / values / percentages
# stay distinct. This is the SAFE merge signal: embedding similarity collapses
# antonyms and ID-suffixed entities (curiosity_signal_3160 vs _30162) even at
# 0.90; lexical equality does not. Set to 1 to enable.
# DEFAULT OFF: existing rows store v1 normalized_label. Enabling v2 changes the
# dedup key, so a re-mention of an existing node (e.g. "DriveEngine", stored
# "driveengine") computes a v2 key ("drive engine") that ON CONFLICT no longer
# matches -> a DUPLICATE node is inserted and groundedness splits. v2 must be
# enabled ATOMICALLY WITH the backfill that recomputes normalized_label for
# existing rows. See docs/investigation-dedup-analogy-waste.md.
NORMALIZE_V2 = os.environ.get("NMEM_SYM_NORMALIZE_V2", "0") == "1"
# Clustering seeds only nodes created since the last full cycle (incremental),
# so a node is a clustering seed exactly once — the cycle it is born — gets one
# KNN top-CLUSTER_KNN_K look, and is never re-examined. Variants that arrive
# later, or that fall outside a dense node's top-K, are never paired (measured:
# ~35% of merge-eligible near-dup pairs had no edge at all). Every Nth full
# cycle, re-seed ALL nodes (since=None). 0 disables the periodic full rescan.
# DEFAULT OFF: Phase-0 dry-runs showed a full rescan at 0.90 would apply
# ID/number-collision false-merges (e.g. distinct curiosity_signal_* entities
# collapsed into one, because digit suffixes barely move the embedding). Do NOT
# enable until the merge-safety guard (digit/number-mismatch => never merge) is
# in place. See docs/investigation-dedup-analogy-waste.md.
CLUSTER_FULL_RESCAN_EVERY = int(os.environ.get("NMEM_SYM_CLUSTER_FULL_RESCAN_EVERY", "0"))
# KNN neighbors examined per seed node in find_similar_pairs. Higher catches
# variants in dense embedding neighborhoods at more index cost per seed.
CLUSTER_KNN_K = int(os.environ.get("NMEM_SYM_CLUSTER_KNN_K", "20"))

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

# ── Retention / pruning (nightly, see dreamstate.run_retention) ───────
# The generative cycle (hypotheses, causal predictions, analogies,
# coactivations) grows unbounded without this. Rules are status/deadline-aware
# — grounded hypotheses and confirmed rows are kept far longer than raw
# speculative/candidate output. Defaults are the "conservative" profile;
# override per-install via env. Deletes run batched (RETENTION_BATCH) so the
# first backlog cleanup doesn't take a long lock or bloat WAL.
RETENTION_ENABLED = os.environ.get("NMEM_SYM_RETENTION_ENABLED", "1") == "1"
RETENTION_BATCH = int(os.environ.get("NMEM_SYM_RETENTION_BATCH", "5000"))
# Hypotheses: keep grounded knowledge long; expire raw speculation and
# already-superseded/disputed rows sooner.
RETENTION_SPECULATIVE_TTL_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_SPECULATIVE_TTL_DAYS", "21"))
RETENTION_SUPERSEDED_TTL_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_SUPERSEDED_TTL_DAYS", "14"))
RETENTION_GROUNDED_TTL_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_GROUNDED_TTL_DAYS", "90"))
# Predictions: drop resolved (outcome known) after a TTL, and pending rows
# whose own deadline (expected_by) has passed unresolved plus a grace period.
# Deadline-less pending rows fall back to a created_at TTL.
RETENTION_PREDICTION_RESOLVED_TTL_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_PREDICTION_RESOLVED_TTL_DAYS", "21"))
RETENTION_PREDICTION_PENDING_GRACE_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_PREDICTION_PENDING_GRACE_DAYS", "7"))
RETENTION_PREDICTION_PENDING_TTL_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_PREDICTION_PENDING_TTL_DAYS", "30"))
# Analogies: all sit at 'candidate' until (rarely) confirmed; expire old
# candidates. Confirmed analogies are kept (no TTL here).
RETENTION_ANALOGY_TTL_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_ANALOGY_TTL_DAYS", "21"))
# Coactivations below the hebbian shortcut threshold that haven't fired
# recently will never create an edge — safe to drop.
RETENTION_COACT_STALE_DAYS = int(os.environ.get("NMEM_SYM_RETENTION_COACT_STALE_DAYS", "30"))
# Pending utterances (desire-to-communicate): an undelivered candidate past this TTL was
# never worth saying at the right moment → flipped to 'dropped' (shorter, like the orphan-
# hypothesis signal). Delivered/dropped history is hard-pruned after the longer TTL.
RETENTION_PENDING_UTTERANCE_TTL_DAYS = int(
    os.environ.get("NMEM_SYM_RETENTION_PENDING_UTTERANCE_TTL_DAYS", "14"))
RETENTION_PENDING_UTTERANCE_DELIVERED_TTL_DAYS = int(
    os.environ.get("NMEM_SYM_RETENTION_PENDING_UTTERANCE_DELIVERED_TTL_DAYS", "30"))
DREAMSTATE_HOLE_MIN_SIMILARITY = 0.5
# Upper bound for structural-hole detection. Pairs at or above this
# similarity are clustering's turf (see cluster.py::run_clustering),
# not structural holes worth bridging. Without this cap, ≥ 0.90 pairs
# that fell through cluster.py's dead zone (mismatched node_type or
# temporal/event skip) get re-flagged as holes every dreamstate cycle
# and generate unresolvable curiosity signals — the only mechanism
# that could create the missing edge is the one that skipped it.
# Defaults to MERGE_THRESHOLD so the two subsystems don't overlap.
# See docs/issue-clustering-dead-zone.md.
DREAMSTATE_HOLE_MAX_SIMILARITY = MERGE_THRESHOLD
DREAMSTATE_HOLE_SAMPLE_MULTIPLIER = 3

# Hypothesis generation
# Hypothesis generator (rewritten in 0.5.1)
# Raised the hop floor from 2 → 3 because 2 hops mathematically guarantees
# "A and B share a common neighbour" which is trivially true in dense graphs.
# The constant is now actually consulted by hypothesis.find_novel_paths()
# (pre-0.5.1 the floor was hardcoded `< 2` and ignored this value).
HYPOTHESIS_MIN_HOPS = int(os.environ.get("NMEM_SYM_HYPOTHESIS_MIN_HOPS", "3"))
HYPOTHESIS_MIN_NOVELTY = 0.3      # stage 2 filter threshold
HYPOTHESIS_MIN_PLAUSIBILITY = 0.5 # stage 3 minimum to store
HYPOTHESIS_MAX_PER_ACTIVATION = 10 # cap hypotheses per activate() call

# 0.5.4 — Hypothesis grounding feedback loop. Closes the gap the audit
# flagged: nothing in nmem-sym ever called update_hypothesis_status, so
# every hypothesis stayed 'speculative' until TTL archival at 30 days.
# Auto-grounding scans pending hypotheses every dreamstate cycle and
# transitions matching ones to 'grounded' based on LTM evidence
# similarity.
HYPOTHESIS_AUTO_GROUND = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_AUTO_GROUND", "1") == "1"
# A4 — joint hypothesis posterior. When on, whenever a hypothesis's evidence
# changes during auto-grounding the posterior over its competing set is
# re-normalised (softmax of evidence_score), so competitors hold a shared
# distribution (A=.54/B=.31/C=.15) rather than independent scores — the substrate
# for experiment-selection-by-discrimination. Off by default → posterior stays NULL
# and no extra queries run (byte-identical).
HYPOTHESIS_POSTERIOR_ENABLED = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_POSTERIOR", "0") == "1"
# Softmax temperature for the posterior (>0; higher = flatter distribution).
HYPOTHESIS_POSTERIOR_TEMPERATURE = float(
    os.environ.get("NMEM_SYM_HYPOTHESIS_POSTERIOR_TEMPERATURE", "1.0"))
# Cosine similarity threshold for matching pending hypotheses to LTM
# entries. Same shape as the 0.5.3 prediction default — 0.6 is a
# sensible compromise between coverage and false-positive rate.
HYPOTHESIS_GROUNDING_SIMILARITY = float(
    os.environ.get("NMEM_SYM_HYPOTHESIS_GROUNDING_SIMILARITY", "0.6"))
# Minimum age before a hypothesis is considered for auto-grounding.
# Gives external observation a chance to land before the grounder
# starts searching. Same shape as the prediction grounder.
HYPOTHESIS_GROUNDING_MIN_AGE_HOURS = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_GROUNDING_MIN_AGE_HOURS", "24"))
# Maximum age before a hypothesis is considered "stale" for grounding
# purposes — it still survives until TTL archival at 30 days, but the
# grounder stops searching for evidence past this window.
HYPOTHESIS_GROUNDING_TTL_HOURS = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_GROUNDING_TTL_HOURS", "168"))

# Hub-degree filter for hypothesis path generation (D2's experiment-node
# case). Nodes whose degree puts them in the top N percentile of the graph
# are excluded as path intermediates — they connect to everything and produce
# vacuous "X → hub → Y" hypotheses. Defaults to top 1% blacklisted (=99th
# percentile cutoff). Set 100 to disable the filter entirely.
HYPOTHESIS_HUB_DEGREE_PERCENTILE = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_HUB_DEGREE_PERCENTILE", "99")
)
# Below this node count the hub filter is skipped — on tiny graphs every
# node looks like a hub. Sized to match the analogy-corpus-volume note in
# multi-deployment-synthesis.md.
HYPOTHESIS_HUB_MIN_GRAPH_SIZE = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_HUB_MIN_GRAPH_SIZE", "200")
)

# Edge-type weights for hypothesis path quality scoring (D4's 98.5%
# topological vs <1% causal data). A path's quality is the sum of its
# edges' weights divided by length; paths composed entirely of associative
# edges are rejected before scoring. Defaults to: causal/mechanism = 1.0,
# structural = 0.5, temporal = 0.5, associative = 0.2, others = 0.7.
HYPOTHESIS_EDGE_TYPE_WEIGHTS: dict[str, float] = {
    # Filled at module load below (after edge-type groups are defined).
}

# 0.6.0 — hypothesis architecture. Migration 010 adds the columns these
# flags toggle. See .dev-notes/0.6.0-implementation-plan.md.
#
# Journal dual-write — every stored hypothesis also writes an nmem journal
# entry tagged with the hypothesis id. The journal entry's natural
# consolidation path (decay vs promote-to-LTM) becomes the substrate's
# signal of importance. Default on. Set to 0 for sessions running against
# an older nmem without the Memory.get_entry_tier() readback API — the
# closed-loop hypothesis machinery still works, just without journal-
# mediated TTL.
HYPOTHESIS_JOURNAL_DUAL_WRITE = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_JOURNAL_DUAL_WRITE", "1") == "1"
# Days a journal-orphaned hypothesis (journal entry decayed without
# reaching LTM, evidence_score still zero) survives before being archived.
# Shorter than the standard 30-day TTL — absence of substrate interest is
# a soft refutation signal.
HYPOTHESIS_ORPHAN_TTL_DAYS = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_ORPHAN_TTL_DAYS", "3"))
# Closed-loop evidence accumulation thresholds. User-locked to N=3:
# "slower learning is fine" — a hypothesis transitions to grounded or
# disputed only after this many supporting (or refuting) observations.
# The refutation threshold is independent so deployments can prefer
# faster refutation than confirmation if their data warrants.
HYPOTHESIS_EVIDENCE_THRESHOLD = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_EVIDENCE_THRESHOLD", "3"))
HYPOTHESIS_REFUTATION_THRESHOLD = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_REFUTATION_THRESHOLD", "3"))

# 0.6.0 Stage C — surprise triggers + abductive shape. When enabled,
# events like prediction.failed and hypothesis.disputed trigger an
# abductive generator that proposes candidate causes for the surprise.
# Default on — this is the headline "hypothesise like a human" change.
HYPOTHESIS_ABDUCTIVE_ENABLED = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_ABDUCTIVE_ENABLED", "1") == "1"

# Per-event-source rate limit to prevent a storm of failed predictions
# from spawning thousands of abductive hypotheses. After this many
# abductive hypotheses have been generated for one surprise_source.kind
# in one hour, further triggers are dropped (logged at info).
HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_PER_HOUR", "20"))

# Max candidate causes returned by one abductive pass. The generator
# activates from the observation, finds candidate causes, ranks them,
# and asks the LLM about the top-N. Bigger N = more LLM cost.
HYPOTHESIS_ABDUCTIVE_MAX_HYPOTHESES = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_HYPOTHESES", "5"))

# 0.6.0 Stage D — other hypothesis shapes. Each runs autonomously when
# enabled and either runs in dreamstate (mechanistic, counterfactual)
# or fires event-driven (exception, analogical_completion). Mechanistic
# defaults on because it fills in mechanism metadata the 0.5.0 substrate
# push asks for; counterfactual defaults off because it's corpus-bound
# (needs grounded chains, opt-in per deployment).
HYPOTHESIS_MECHANISTIC_ENABLED = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_MECHANISTIC_ENABLED", "1") == "1"
HYPOTHESIS_COUNTERFACTUAL_ENABLED = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_COUNTERFACTUAL_ENABLED", "0") == "1"
HYPOTHESIS_EXCEPTION_ENABLED = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_EXCEPTION_ENABLED", "1") == "1"
HYPOTHESIS_ANALOGICAL_COMPLETION_ENABLED = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_ANALOGICAL_COMPLETION_ENABLED", "1") == "1"

# 0.6.0 Stage F — competition / supersession. When enabled, new
# hypotheses are checked against existing same-type rows for path-node
# overlap (Jaccard similarity above HYPOTHESIS_COMPETITION_JACCARD); a
# grounded hypothesis marks its competitors superseded. Refinement —
# off-by-default would be safe, but on-by-default surfaces explanation
# alternatives that the system can actually evaluate, which matches the
# 0.6.0 "hypothesise like a human" theme.
HYPOTHESIS_COMPETITION_ENABLED = os.environ.get(
    "NMEM_SYM_HYPOTHESIS_COMPETITION_ENABLED", "1") == "1"
HYPOTHESIS_COMPETITION_JACCARD = float(
    os.environ.get("NMEM_SYM_HYPOTHESIS_COMPETITION_JACCARD", "0.7"))

# Prediction plugin
PREDICTION_MAX_HOPS = 4
PREDICTION_DECAY_FACTOR = 0.7
PREDICTION_MAX_NODES = 30
PREDICTION_TIMEOUT_MS = 200
PREDICTION_THRESHOLD_SCALE = 0.7
# Raised 0.1 → 0.3 (2026-09): a 0.1 floor stored 10%-confidence guesses, flooding
# symbol_predictions with low-value speculation. 0.3 keeps only predictions the graph
# is meaningfully confident in. Env-tunable if this proves too aggressive/lax.
PREDICTION_MIN_CONFIDENCE_TO_STORE = float(
    os.environ.get("NMEM_SYM_PREDICTION_MIN_CONFIDENCE_TO_STORE", "0.3"))
PREDICTION_UNCERTAIN_THRESHOLD = 0.3

# Novelty gate (2026-09): skip (re-)generating a prediction whose action already has an
# OPEN pending prediction — re-deriving a question we can't yet answer is wasted compute,
# not cognition. An action becomes re-predictable once grounding resolves its pending
# predictions (i.e. we actually learned the outcome). Default on; set to 0 to revert.
PREDICTION_NOVELTY_GATE_ENABLED = os.environ.get(
    "NMEM_SYM_PREDICTION_NOVELTY_GATE", "1") == "1"
PREDICTION_DREAMSTATE_ENABLED = os.environ.get("NMEM_SYM_PREDICTION_DREAMSTATE_ENABLED", "1") == "1"
PREDICTION_MAX_RECENT_ACTIONS = 10
PREDICTION_ACTION_LOOKBACK_HOURS = 24
PREDICTION_GROUNDING_LOOKBACK_HOURS = 48

# Adaptive depth (coarse-to-detailed planning)
PREDICTION_ADAPTIVE_DEPTH = os.environ.get("NMEM_SYM_PREDICTION_ADAPTIVE_DEPTH", "1") == "1"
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

# Cosine similarity threshold for prediction outcome grounding.
# _dreamstate_ground searches nmem_long_term_memory for entries whose
# embedding similarity to the predicted outcome label exceeds this
# threshold.
#
# 0.5.3: default lowered from 0.7 → 0.6 after 0.4.4 confirmed predictions
# actually persist (the PREDICTION_DEADLINE_FACTOR rename made the
# store_predictions path work for the first time, exposing real grounding
# rates). 0.7 was an inherited conservative default; deployment data on
# observation-style content suggested it was starving valid matches.
# Deployments that explicitly set the env var are unaffected.
PREDICTION_GROUNDING_SIMILARITY = float(os.environ.get("NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY", "0.6"))

# LLM-judged grounding. Abstract predicted outcome labels ("Severity 7/10")
# rarely clear the embedding-similarity gate against concretely-worded memory
# entries, so pure vector matching under-confirms. When enabled, grounding
# gathers broader candidate memories (down to the lower candidate-similarity
# floor) and asks the LLM whether the predicted outcome actually occurred.
# Opt-in; falls back to embedding-only grounding when off or on LLM failure.
PREDICTION_GROUNDING_LLM_ENABLED = os.environ.get("NMEM_SYM_PREDICTION_GROUNDING_LLM", "0") == "1"
PREDICTION_GROUNDING_LLM_CANDIDATE_SIMILARITY = float(
    os.environ.get("NMEM_SYM_PREDICTION_GROUNDING_LLM_CANDIDATE_SIMILARITY", "0.25")
)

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

# Pressure-driven heartbeat — how the driver loop decides WHEN to evaluate. "timer"
# (default) = the fixed ~1s poll (byte-identical to prior behaviour). "event" = wake on
# accumulated pressure: sleep until a drive is projected to cross threshold (or an event
# raises one), using lazy compute-on-read decay. See docs/design/pressure-driven-heartbeat.md.
# Requires DRIVES_ENABLED=1; only the host driver loop reads it.
DRIVES_WAKE_MODE = os.environ.get("NMEM_SYM_DRIVES_WAKE_MODE", "timer")

# A1 — honest, outcome-gated discharge. When on: (a) the drive accumulator
# interprets each intent handler's return value as an outcome_strength in [0, 1]
# and scales pressure relief by it (None → 1.0 = fully handled); and (b) the
# bridge's built-in stub handlers for outward intents (communicate,
# ground_sensory) report 0.0 instead of silently succeeding, so a drive is only
# relieved to the extent a real handler (e.g. a host speech/actuator handler
# registered via drives.on_intent) actually satisfied it. Off by default →
# handler return values are IGNORED and any non-raising handler fully discharges,
# byte-identical to the pre-A1 behaviour. Requires DRIVES_ENABLED=1.
DRIVES_HONEST_DISCHARGE = os.environ.get("NMEM_SYM_DRIVES_HONEST_DISCHARGE", "0") == "1"

# A5 — revive drives -> goals. When on, a fired drive intent that carries a
# specific (targeted) concern becomes a durable, decomposable goal
# (source_type='drive_intent'), deduped per concern, so persistent pressure gets a
# goal-shaped objective the goal system pursues — and A2's goal-achievement reward
# then closes on it. Requires GOALS_ENABLED (only meaningful when the goals
# subsystem runs to pursue them). Off by default → no goals created (byte-identical).
DRIVES_CREATE_GOALS = os.environ.get("NMEM_SYM_DRIVES_CREATE_GOALS", "0") == "1"

# ── A2 — utility-weighted plasticity ─────────────────────────
# When on, achieving a goal reinforces the procedures that achieved it by the
# ACHIEVED UTILITY (the goal's progress) — not just by prediction-correctness:
# each such procedure gets a successful trial and the utility is blended into a
# `reward` EWMA (smoothed achieved value, mirroring the somatic_marker EWMA on
# edges), and procedure retrieval (find_matching_procedures) factors reward into
# ranking. Off by default → goal achievement performs no plasticity and ranking
# ignores reward, byte-identical to pre-A2. Meaningful with GOALS enabled.
UTILITY_PLASTICITY_ENABLED = os.environ.get("NMEM_SYM_UTILITY_PLASTICITY", "0") == "1"
# EWMA smoothing for the procedure reward signal (0..1; higher = faster tracking).
UTILITY_REWARD_ALPHA = float(os.environ.get("NMEM_SYM_UTILITY_REWARD_ALPHA", "0.3"))

# ── Experiential loop — consolidation, memory & world-model (Slice D+) ─
# Episode consolidation (Slice D): sweep symbol_episodes into a per-situation ledger
# (symbol_consolidated_patterns) distilling recurring strategies (what works) and failure
# memory (what keeps failing) a proposer can read before acting. Off by default → no table,
# no behaviour change (byte-identical). See consolidation.py.
CONSOLIDATION_ENABLED = os.environ.get("NMEM_SYM_CONSOLIDATION_ENABLED", "0") == "1"

# Structured failure memory (Slice D+): distil failing outcomes into symbol_failures and
# surface analogous prior failures by similarity before acting (negative-transfer protection).
# Off by default → no table, no recording, no surfacing (byte-identical). See failures.py.
FAILURE_MEMORY_ENABLED = os.environ.get("NMEM_SYM_FAILURE_MEMORY", "0") == "1"

# Conditional self-model (Slice D+): accrue per-capability success stats with a metacognitive
# stance — known-strong, known-weak, or unfamiliar ('test rather than assume') — surfaced
# before acting. Off by default → no table, no update, no surfacing (byte-identical). See capability.py.
SELF_CAPABILITY_ENABLED = os.environ.get("NMEM_SYM_SELF_CAPABILITY", "0") == "1"

# Strategy memory above procedures (Slice D+): promote recurring procedure edge-type shapes
# into portable strategies that transfer across tasks, surfaced to the proposer. Off by
# default → no table, no induction, no surfacing (byte-identical). See strategy.py.
STRATEGY_MEMORY_ENABLED = os.environ.get("NMEM_SYM_STRATEGY_MEMORY", "0") == "1"

# Typed world-model (Slice D+): accumulate observed (state, action, next_state) transitions
# and read back P(S'|S,A) as a smoothed distribution — a forward model over outcomes. Off by
# default → no table, no recording (byte-identical). See world_model.py.
WORLD_MODEL_ENABLED = os.environ.get("NMEM_SYM_WORLD_MODEL", "0") == "1"

# Dreamstate expected-gain budgeting (Slice D+): track each offline op's rolling yield and skip
# consistently low-return ops, spending compute where expected gain is highest. Off by default
# → every op runs as before (should_run_op always True; byte-identical). See gain_budget.py.
DREAMSTATE_GAIN_BUDGET_ENABLED = os.environ.get("NMEM_SYM_DREAMSTATE_GAIN_BUDGET", "0") == "1"

# ── Communication drive ─
# Communication drive: intrinsic motivation to express grounded concepts
# Only meaningful when nmem-sym-sensor is connected and has learned sound units.
# Disabled by default — enable when sensory system has enough grounded vocabulary.
COMMUNICATION_DRIVE_ENABLED = os.environ.get("NMEM_SYM_COMMUNICATION_DRIVE", "0") == "1"

# ── Outcome surprise (endogenous prediction-error on actions) ─
# The "something worth saying" generator (see docs/design/desire-to-communicate.md).
# The drive loop discharges pressure by ACHIEVED outcome strength but holds no
# EXPECTED value to be surprised against. When on, each recorded action outcome is
# appraised against a per-(source, action_type) EWMA of past achieved strength: the
# signed gap `actual − expected` is the surprise. A gap that clears both an absolute
# floor and a per-key z-threshold emits an endogenous `outcome.surprising` drive
# event — no timer, no injection. Off by default → record_action_outcome is
# byte-identical to pre-surprise. Both better- and worse-than-expected fire (the
# event carries signed delta + valence); the threshold is on magnitude.
OUTCOME_SURPRISE_ENABLED = os.environ.get("NMEM_SYM_OUTCOME_SURPRISE", "0") == "1"
# EWMA smoothing for the expectation + surprise-magnitude baselines (0..1; higher =
# faster tracking, shorter memory of "what I expected here").
OUTCOME_SURPRISE_ALPHA = float(os.environ.get("NMEM_SYM_OUTCOME_SURPRISE_ALPHA", "0.3"))
# Minimum prior observations for a (source, action_type) key before it can fire — an
# expectation formed from <N samples is noise, not a prediction worth being surprised
# against. The first N outcomes only train the baseline.
OUTCOME_SURPRISE_MIN_SAMPLES = int(os.environ.get("NMEM_SYM_OUTCOME_SURPRISE_MIN_SAMPLES", "3"))
# Absolute magnitude floor: a gap smaller than this never fires, however collapsed the
# key's variance (mirrors appraisal.py's 0.15 arousal-deviation floor). Keeps the grain
# meaningful — no "worth saying" over trivial deltas.
OUTCOME_SURPRISE_FLOOR = float(os.environ.get("NMEM_SYM_OUTCOME_SURPRISE_FLOOR", "0.15"))
# Per-key z-threshold: the gap must exceed this many times the key's own running mean
# surprise magnitude to fire — "surprising FOR THIS drive/action", not a global constant.
OUTCOME_SURPRISE_Z = float(os.environ.get("NMEM_SYM_OUTCOME_SURPRISE_Z", "2.0"))

# ── Pending utterances (the "worth saying" CONSUMER) ─────────
# Stage ② of desire-to-communicate: turn an endogenous `outcome.surprising` event into a
# stored CANDIDATE UTTERANCE — the thing the system has decided is worth saying, held until
# the right moment/recipient (Stages ③/④, not yet built). When on, a dedicated drive-event
# subscriber renders a templated utterance from the surprise payload, runs it through a
# relevance gate, and persists it to `symbol_pending_utterances` (status='pending'). Off by
# default → no subscriber, no table, no behaviour change. Deliberately decoupled from the
# abductive surprise path (HYPOTHESIS_ABDUCTIVE_ENABLED) — different consumer, own switch.
PENDING_UTTERANCES_ENABLED = os.environ.get("NMEM_SYM_PENDING_UTTERANCES", "0") == "1"
# Minimum relevance for a surprise to be worth storing as an utterance. The relevance term
# (`relevance_to_you`) is a STUB today (returns 1.0 — the seam where the recipient model
# plugs in), so the default 0.0 stores every surprise; raise once relevance is real.
PENDING_UTTERANCE_MIN_RELEVANCE = float(
    os.environ.get("NMEM_SYM_PENDING_UTTERANCE_MIN_RELEVANCE", "0.0"))
# LLM phrasing: when on AND an LLM (backends+model) is available, render_utterance rephrases
# the candidate utterance naturally via one short vLLM call; any failure / empty backends →
# the deterministic template. Off → template (cheap, deterministic).
PENDING_UTTERANCE_LLM_PHRASING = os.environ.get(
    "NMEM_SYM_PENDING_UTTERANCE_LLM_PHRASING", "0") == "1"
PENDING_UTTERANCE_LLM_TIMEOUT_MS = int(
    os.environ.get("NMEM_SYM_PENDING_UTTERANCE_LLM_TIMEOUT_MS", "4000"))

# ── Recipient model ("model of the other" — relevance_to_you) ─
# The pending-utterance consumer scores each surprise's relevance to a RECIPIENT: who they
# are, what they care about (interests), and the cost of interrupting them. This is the
# `relevance_to_you` half of worth_saying, and it powers both the addressee choice and the
# social-cost gate. nmem-sym ships NO default recipient and NO domain interests — the HOST
# registers recipients (recipients.register_recipient) with real per-person interests, so
# nmem-sym stays generic/agent-agnostic. An empty registry → best_match is permissive
# (relevance 1.0, no addressee), i.e. pre-recipient behaviour. For standalone/testing a
# single recipient can be seeded from env (default: none).
RECIPIENT_ID = os.environ.get("NMEM_SYM_RECIPIENT_ID", "")
RECIPIENT_NAME = os.environ.get("NMEM_SYM_RECIPIENT_NAME", "")
RECIPIENT_INTERESTS = [s.strip() for s in
                       os.environ.get("NMEM_SYM_RECIPIENT_INTERESTS", "").split(",")
                       if s.strip()]
# Cost of interrupting this recipient (0..1) — used by the social-cost "don't cry wolf"
# gate at delivery time (worth_contacting = magnitude·relevance − interrupt_cost).
RECIPIENT_INTERRUPT_COST = float(os.environ.get("NMEM_SYM_RECIPIENT_INTERRUPT_COST", "0.5"))
# Embedding relevance: when on AND an embedder is injected, recipients.relevance scores
# semantic cosine similarity between a recipient's interests and the surprise subject,
# instead of token overlap ("a bug in production" ≈ interest "code regression"). Off /
# no embedder → token overlap (the generic, dependency-free default).
PENDING_UTTERANCE_EMBEDDING_RELEVANCE = os.environ.get(
    "NMEM_SYM_PENDING_UTTERANCE_EMBEDDING_RELEVANCE", "0") == "1"

# ── Utterance dispatch (deliver at the opportune moment — Stages ③+④) ─
# The host calls dispatch_pending(pool, deliver) — typically when a recipient becomes
# reachable (e.g. a live channel opens) — to deliver stored utterances that are worth the
# interruption NOW. A pending utterance delivers only when its addressee is registered and
# `present_now`, and its social-cost score clears the threshold:
#   worth = magnitude·relevance − interrupt_cost ≥ PENDING_UTTERANCE_WORTH_THRESHOLD
# Presence-triggered, not timed — endogenous. Delivery itself is an injected callable so
# nmem-sym never depends on a channel (dj-twin/Teams live in the host).
PENDING_UTTERANCE_WORTH_THRESHOLD = float(
    os.environ.get("NMEM_SYM_PENDING_UTTERANCE_WORTH_THRESHOLD", "0.0"))
# Max pending utterances considered per dispatch call.
PENDING_DISPATCH_BATCH = int(os.environ.get("NMEM_SYM_PENDING_DISPATCH_BATCH", "20"))
# Opportune-recall context boost: when dispatch is given the live conversation topic (+ an
# embedder), an on-topic utterance's worth is scaled by (1 + BOOST·ctx_sim), ctx_sim∈[0,1]
# cosine of topic vs the utterance's stored embedding. 0 → presence-only (no topic effect);
# higher → more eager to surface on-topic. Clamped ≥0 so it only ever boosts, never suppresses.
PENDING_UTTERANCE_CONTEXT_BOOST = float(
    os.environ.get("NMEM_SYM_PENDING_UTTERANCE_CONTEXT_BOOST", "1.0"))
# Learned comms-value (Phase 1 return-loop): when on, dispatch scales worth by how well past
# utterances from this (source, action_type) landed — the per-`(comms:source, action_type)`
# response EWMA in symbol_outcome_expectations (fed by record_comms_response). Factor =
# clamp(0.5 + pred_ewma, MIN..MAX) once the key has ≥ MIN_SAMPLES responses, else 1.0 (neutral).
# pred_ewma is the mean response outcome; 0.5 responses → neutral, higher amplifies, lower
# suppresses — a LEARNED "don't cry wolf". Off → factor pinned 1.0 (byte-identical to today).
# CALIBRATION: the host's v1 response score is embedding cosine (reply vs utterance), which
# can center below 0.5 even for on-topic replies → keys may drift <1 and self-suppress. The
# MIN clamp bounds that downside; raise NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE_MIN toward 1.0
# if it goes too quiet, or move to an LLM-judged response score.
PENDING_UTTERANCE_COMMS_VALUE = os.environ.get(
    "NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE", "0") == "1"
PENDING_UTTERANCE_COMMS_VALUE_MIN_SAMPLES = int(
    os.environ.get("NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE_MIN_SAMPLES", "3"))
PENDING_UTTERANCE_COMMS_VALUE_MIN = float(
    os.environ.get("NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE_MIN", "0.5"))
PENDING_UTTERANCE_COMMS_VALUE_MAX = float(
    os.environ.get("NMEM_SYM_PENDING_UTTERANCE_COMMS_VALUE_MAX", "1.5"))

# ── Recall drive (amplifies nmem's autonomous retrieve) ──────
# When enabled, a 'recall' drive competes in the meta-arbiter; on firing it
# reaches back into the connected nmem via request_surface() to proactively
# surface relevant memory/skills. Retrieval belongs to nmem (the conscious
# layer) — nmem-sym only decides *when* to ask. Off by default; inert without a
# connected nmem that exposes request_surface.
RECALL_DRIVE_ENABLED = os.environ.get("NMEM_SYM_RECALL_DRIVE", "0") == "1"
# Agent id used for the surface request (nmem retrieval is per-agent; the
# symbolic substrate is agent-agnostic, so a single configured id is used).
RECALL_AGENT_ID = os.environ.get("NMEM_SYM_RECALL_AGENT_ID", "default")

# ── Per-problem pressure ("Concerns", 0.8.0) ─────────────────
# Decompose global drive pressure into object-bound concerns so a specific
# festering problem can dominate and get a *targeted* action, while diffuse
# background pressure still behaves as before. Requires DRIVES_ENABLED=1.
# When off, the concern store is never constructed and drives are byte-for-byte
# identical to 0.7.0 (aside from the Bug-1 relief fix). See .dev-notes/0.8.0.
CONCERNS_ENABLED = os.environ.get("NMEM_SYM_CONCERNS_ENABLED", "0") == "1"
# Concerns below this pressure are evicted (the problem stopped mattering).
CONCERN_FLOOR = float(os.environ.get("NMEM_SYM_CONCERN_FLOOR", "0.05"))
# Max concerns retained per drive; lowest-pressure evicted on overflow.
CONCERN_MAX_PER_DRIVE = int(os.environ.get("NMEM_SYM_CONCERN_MAX_PER_DRIVE", "50"))
# Per-second decay applied to every concern each tick.
CONCERN_DECAY = float(os.environ.get("NMEM_SYM_CONCERN_DECAY", "0.003"))

# Mirror nmem's pending curiosity signals into concerns (Phase 2). Requires
# CONCERNS_ENABLED=1 and a connected nmem. Off by default.
CURIOSITY_CONCERNS_ENABLED = os.environ.get("NMEM_SYM_CURIOSITY_CONCERNS", "0") == "1"
# Only signals at/above this composite_score are mirrored (skip trivia).
CURIOSITY_CONCERN_MIN_COMPOSITE = float(os.environ.get("NMEM_SYM_CURIOSITY_MIN_COMPOSITE", "0.5"))
# Multiplier from a signal's composite_score (0-1) to concern pressure.
CURIOSITY_CONCERN_SCALE = float(os.environ.get("NMEM_SYM_CURIOSITY_SCALE", "1.0"))
# Minimum seconds between curiosity→concern syncs (the sync polls nmem's DB).
CURIOSITY_SYNC_INTERVAL = float(os.environ.get("NMEM_SYM_CURIOSITY_SYNC_INTERVAL", "30.0"))
# Max pending signals pulled per sync.
CURIOSITY_SYNC_LIMIT = int(os.environ.get("NMEM_SYM_CURIOSITY_SYNC_LIMIT", "20"))

# Persist native concerns to symbol_concerns so a festering problem survives a
# restart (rumination). Requires CONCERNS_ENABLED=1. Off by default. Mirrored
# (curiosity) concerns are NOT persisted — they re-derive from nmem on sync.
CONCERN_PERSISTENCE_ENABLED = os.environ.get("NMEM_SYM_CONCERN_PERSISTENCE", "0") == "1"
# Minimum seconds between debounced concern flushes (concerns mutate every tick,
# so per-mutation writes would be far too chatty).
CONCERN_PERSIST_INTERVAL = float(os.environ.get("NMEM_SYM_CONCERN_PERSIST_INTERVAL", "60.0"))

# Per-concern neglect (self-model #4): a concern reinforced this many times but
# never acted on, older than this many seconds, is flagged neglected and boosted
# so it can eventually win the arbiter. Analysed under SELF_MODEL_ATTENTION_PATTERNS.
CONCERN_NEGLECT_MIN_REINFORCED = int(os.environ.get("NMEM_SYM_CONCERN_NEGLECT_MIN_REINFORCED", "8"))
CONCERN_NEGLECT_MIN_AGE_S = float(os.environ.get("NMEM_SYM_CONCERN_NEGLECT_MIN_AGE_S", "300.0"))
CONCERN_NEGLECT_BOOST = float(os.environ.get("NMEM_SYM_CONCERN_NEGLECT_BOOST", "0.2"))

# ── Extrinsic motivation: Obligations (0.9.0) ────────────────
# The first EXTRINSIC driver: commitments to external requestors, with
# deadline-driven pressure that competes with the intrinsic drives via a
# meta-arbiter. Requires DRIVES_ENABLED=1. Off by default. See
# .dev-notes/0.9.0-obligation-extrinsic-motivation.md.
OBLIGATIONS_ENABLED = os.environ.get("NMEM_SYM_OBLIGATIONS_ENABLED", "0") == "1"
# Meta-arbiter weight for obligation pressure vs intrinsic drive pressure.
EXTRINSIC_WEIGHT = float(os.environ.get("NMEM_SYM_EXTRINSIC_WEIGHT", "1.0"))
# Base obligation pressure (scaled by authority × urgency × reliability).
OBLIGATION_BASE_PRESSURE = float(os.environ.get("NMEM_SYM_OBLIGATION_BASE_PRESSURE", "1.0"))
OBLIGATION_MAX_PRESSURE = float(os.environ.get("NMEM_SYM_OBLIGATION_MAX_PRESSURE", "3.0"))
# Pressure-curve time constant (hours): urgency = exp(-remaining/τ). Smaller τ
# ⇒ the ramp starts later and is steeper.
OBLIGATION_TAU_HOURS = float(os.environ.get("NMEM_SYM_OBLIGATION_TAU_HOURS", "48.0"))
# An obligation at/above this pressure preempts intrinsic drives entirely.
OBLIGATION_CRITICAL = float(os.environ.get("NMEM_SYM_OBLIGATION_CRITICAL", "0.9"))
# Grace window (hours) after a missed deadline before it breaches.
OBLIGATION_GRACE_HOURS = float(os.environ.get("NMEM_SYM_OBLIGATION_GRACE_HOURS", "24.0"))
# Minimum seconds between actions on the *same* obligation (so a winning
# obligation doesn't re-fire every tick while its goal is still in progress).
OBLIGATION_ACTION_COOLDOWN_S = float(os.environ.get("NMEM_SYM_OBLIGATION_ACTION_COOLDOWN_S", "60.0"))
# Persist requestors + obligations so commitments survive a restart. Requires
# OBLIGATIONS_ENABLED=1. Off by default.
OBLIGATION_PERSISTENCE_ENABLED = os.environ.get("NMEM_SYM_OBLIGATION_PERSISTENCE", "0") == "1"
# Minimum seconds between debounced obligation flushes.
OBLIGATION_PERSIST_INTERVAL = float(os.environ.get("NMEM_SYM_OBLIGATION_PERSIST_INTERVAL", "60.0"))
# Extra pressure multiplier when an obligation's goal is stuck in impasse
# ("I can't make progress on something I owe" → stress). Requires GOALS_ENABLED.
OBLIGATION_IMPASSE_BOOST = float(os.environ.get("NMEM_SYM_OBLIGATION_IMPASSE_BOOST", "0.3"))
# Self-model reliability dimension (0.9.0): below this aggregate fulfil-rate, and
# with at least this many resolved obligations, the system observes itself as
# becoming unreliable.
RELIABILITY_CONCERN_THRESHOLD = float(os.environ.get("NMEM_SYM_RELIABILITY_CONCERN_THRESHOLD", "0.6"))
RELIABILITY_MIN_OBSERVATIONS = int(os.environ.get("NMEM_SYM_RELIABILITY_MIN_OBSERVATIONS", "3"))

# ── Temperament (personality axes) ───────────────────────────
# A preset seeds the four axes; individual env vars override. See §8b of the
# 0.9.0 dev-note. Governs how reliability feeds back into obligation pressure
# and how much attention self-maintenance is guaranteed.
_TEMPERAMENT_PRESETS = {
    "detached":       {"conscientiousness": 0.2, "failure_valence_cost": 0.1, "failure_drive": 0.0,  "self_care_floor": 0.7},
    "conscientious":  {"conscientiousness": 0.8, "failure_valence_cost": 0.3, "failure_drive": 0.3,  "self_care_floor": 0.4},
    "anxious_pleaser":{"conscientiousness": 0.9, "failure_valence_cost": 0.8, "failure_drive": 1.0,  "self_care_floor": 0.1},
    "burnout_prone":  {"conscientiousness": 0.9, "failure_valence_cost": 0.9, "failure_drive": -0.8, "self_care_floor": 0.1},
}
TEMPERAMENT = os.environ.get("NMEM_SYM_TEMPERAMENT", "conscientious")
_temperament_base = _TEMPERAMENT_PRESETS.get(TEMPERAMENT, _TEMPERAMENT_PRESETS["conscientious"])


def _temperament_axis(env_var: str, key: str) -> float:
    v = os.environ.get(env_var)
    return float(v) if v is not None else _temperament_base[key]


# 0..1: how strongly reliability history modulates obligation pressure at all.
CONSCIENTIOUSNESS = _temperament_axis("NMEM_SYM_CONSCIENTIOUSNESS", "conscientiousness")
# 0..1: how much a missed obligation hurts (negative valence / shame).
FAILURE_VALENCE_COST = _temperament_axis("NMEM_SYM_FAILURE_VALENCE_COST", "failure_valence_cost")
# -1..+1: response to accumulated failure — overcompensate(+) vs withdraw(-).
FAILURE_DRIVE = _temperament_axis("NMEM_SYM_FAILURE_DRIVE", "failure_drive")
# 0..1: share of attention the meta-arbiter must reserve for intrinsic drives.
SELF_CARE_FLOOR = _temperament_axis("NMEM_SYM_SELF_CARE_FLOOR", "self_care_floor")

# ── Hypothesis surfacing (search augmentation C1) ────────────
# Appends speculative/grounded graph hypotheses whose path_nodes overlap the
# activated subgraph. Unlike C2-C6 this defaults ON (it long ran ungated), but
# is now flag-guarded so installs can disable it. The query is GIN-indexed on
# path_nodes (idx_symbol_hypotheses_path_nodes); see migration 012.
HYPOTHESES_ENABLED = os.environ.get("NMEM_SYM_HYPOTHESES_ENABLED", "1") == "1"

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
# Near-duplicate guard (investigation-dedup-analogy-waste.md, Fix B). A pair
# whose aligned nodes are near-identical is a duplicate scenario spelled two
# ways, not a cross-domain analogy — yet the semantic score *rewards* it, so
# these dominate output. Reject a candidate when the mean aligned-node cosine
# exceeds this ceiling. Set to 1.0 to disable the guard.
ANALOGY_MAX_ALIGNED_SIM = float(os.environ.get("NMEM_SYM_ANALOGY_MAX_ALIGNED_SIM", "0.92"))
# Also reject a candidate when any aligned source/target pair is joined by a
# `related_to` alias edge — clustering already flagged them as near-duplicates,
# which the ID-based disjointness test cannot see. Off => keep old behavior.
ANALOGY_REJECT_ALIAS_PAIRS = os.environ.get("NMEM_SYM_ANALOGY_REJECT_ALIAS_PAIRS", "1") == "1"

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

# 0.5.2 — Concept-cluster aggregation path in derive_assessments. When
# enabled (default), the self-model produces a second set of capability /
# limitation assessments keyed by domain-meaningful concept clusters
# instead of just `node_type`. See .dev-notes/0.5.2-implementation-plan.md.
SELF_MODEL_CONCEPT_CLUSTERS = os.environ.get(
    "NMEM_SYM_SELF_MODEL_CONCEPT_CLUSTERS", "1") == "1"
# Cosine-distance cutoff for scipy hierarchical agglomerative clustering.
# Lower = more, tighter clusters; higher = fewer, looser clusters. 0.3 is
# a sensible default for sentence-transformers embeddings.
SELF_MODEL_CLUSTER_CUTOFF = float(
    os.environ.get("NMEM_SYM_SELF_MODEL_CLUSTER_CUTOFF", "0.3"))
# Minimum nodes per cluster — singleton or near-singleton clusters
# defeat the point (you get per-node assessments which is what the
# node-type path already produced). Raised to 3 to filter noise.
SELF_MODEL_CLUSTER_MIN_SIZE = int(
    os.environ.get("NMEM_SYM_SELF_MODEL_CLUSTER_MIN_SIZE", "3"))
# 0.5.5: concept-cluster aggregation needs an input set to cluster.
# The primary source is resolved-prediction outcome nodes (so the
# accuracy aggregation is meaningful). When too few predictions have
# been resolved (deployment hasn't yet called confirm_prediction /
# refute_prediction on enough predictions), fall back to clustering
# the top-N most-grounded nodes — this gives meaningful concept
# clusters on any populated graph, and the existing coverage-density
# path in derive_assessments turns them into capability/limitation
# labels regardless of whether predictions are resolved.
#
# Threshold below which the fallback kicks in:
SELF_MODEL_CLUSTER_MIN_OUTCOME_NODES = int(
    os.environ.get("NMEM_SYM_SELF_MODEL_CLUSTER_MIN_OUTCOME_NODES", "20"))
# Fallback corpus size — top N most-grounded nodes used when the
# primary source is too sparse. 200 is plenty for hierarchical
# clustering and well below the 2000-node hard ceiling in
# cluster_concept_nodes.
SELF_MODEL_CLUSTER_FALLBACK_TOP_N = int(
    os.environ.get("NMEM_SYM_SELF_MODEL_CLUSTER_FALLBACK_TOP_N", "200"))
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
# Prediction expected_by deadline factor. Used by PredictionPlugin.store_predictions
# to compute when a pending prediction should be marked expired if not grounded.
# Formula: expected_by = now + (chain_len * 24h * PREDICTION_DEADLINE_FACTOR).
#
# Bug history (0.4.4): prediction.py:842 has read `config.PREDICTION_DEADLINE_FACTOR`
# since the `46f98da` "temporal awareness" commit, but config.py only defined this
# under the `TEMPORAL_` prefix until 0.4.4. Result: every store_predictions() call
# hit AttributeError inside its try/except, zero predictions persisted on every
# deployment, and `total_resolved=0` reports across the substrate-health channel
# turned out to be downstream of a one-letter typo. Renamed to the canonical name
# the call site uses; the old env var (NMEM_SYM_TEMPORAL_PREDICTION_DEADLINE_FACTOR)
# is still honoured as a fallback so deployments setting the old name keep working.
PREDICTION_DEADLINE_FACTOR = float(
    os.environ.get(
        "NMEM_SYM_PREDICTION_DEADLINE_FACTOR",
        os.environ.get("NMEM_SYM_TEMPORAL_PREDICTION_DEADLINE_FACTOR", "2.0"),
    )
)
# Backwards-compatible alias for any external code that imported the old name.
TEMPORAL_PREDICTION_DEADLINE_FACTOR = PREDICTION_DEADLINE_FACTOR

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
# 0.9.0: obligation load raises arousal; the reliability deficit feeds valence
# as guilt (further scaled by temperament conscientiousness × failure_valence_cost).
EMOTION_AROUSAL_WEIGHT_OBLIGATION = float(os.environ.get("NMEM_SYM_EMOTION_AROUSAL_WEIGHT_OBLIGATION", "0.2"))
EMOTION_VALENCE_WEIGHT_GUILT = float(os.environ.get("NMEM_SYM_EMOTION_VALENCE_WEIGHT_GUILT", "0.5"))
EMOTION_INERTIA = float(os.environ.get("NMEM_SYM_EMOTION_INERTIA", "0.8"))
EMOTION_REGULATION_LEARNING = os.environ.get("NMEM_SYM_EMOTION_REGULATION_LEARNING", "1") == "1"
EMOTION_STATE_HISTORY_LIMIT = int(os.environ.get("NMEM_SYM_EMOTION_STATE_HISTORY", "1000"))

# ── Edge types ──────────────────────────────────────────────
# Generic types that apply to any domain.
#
# 0.5.0 reorganisation: the flat DEFAULT_EDGE_TYPES was a single
# frozenset with comment markers ("Temporal", "Causal", etc.) the code
# ignored. The extraction prompt listed all types in one block, which
# biased the LLM toward `related_to` (always defensible). The 0.5.0
# substrate fix surfaces the categories as actual sets the prompt
# uses to enforce a preference order: CAUSAL > MECHANISM > STRUCTURAL
# > TEMPORAL > ASSOCIATIVE. See .dev-notes/0.5.0-implementation-plan.md.
#
# These groups are also re-used by:
#   - 0.5.1 hypothesis path-sampler edge-type weighting
#   - bridge.healthcheck() distribution warnings
#
# All groups are frozensets so callers can union / intersect freely
# (e.g. set domain-specific extensions to a single category).

CAUSAL_EDGE_TYPES: frozenset[str] = frozenset({
    "causes", "prevents", "increases_risk", "decreases_risk",
    "triggers", "resolves",
})

# 0.6.0 Stage C — extraction contradiction detection. When the extractor
# proposes an edge between (A, B) and the graph already has the opposing
# polarity edge between the same pair, fire extraction.contradiction.
# The bridge listens for this event and may trigger a mechanistic
# hypothesis ("under what conditions does each hold?"). The set is
# extensible — add domain-specific pairs as deployments encounter them.
CONTRADICTING_EDGE_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("causes", "prevents"),
    ("triggers", "resolves"),
    ("increases_risk", "decreases_risk"),
    ("confirms", "contradicts"),
    ("temporal_before", "temporal_after"),
})

# Theoretical / evidential relationships that bear *some* mechanism
# but stop short of direct causation. These are the LLM's fallback
# when text supports a relationship but not a strict cause.
MECHANISM_EDGE_TYPES: frozenset[str] = frozenset({
    "correlates_with", "contradicts", "supersedes",
})

STRUCTURAL_EDGE_TYPES: frozenset[str] = frozenset({
    "instance_of", "part_of", "subtype_of",
    "observed_by", "reported_by", "confirmed_by", "disputed_by",
})

TEMPORAL_EDGE_TYPES: frozenset[str] = frozenset({
    "temporal_before", "temporal_after", "concurrent_with", "preceded_by",
})

# Last-resort fallback. The 0.5.0 prompt rewrites `related_to` as a
# last-resort fallback rather than the default. If an extraction
# corpus shows >30% of edges in this category, the substrate is being
# starved — surface in healthcheck.
ASSOCIATIVE_EDGE_TYPES: frozenset[str] = frozenset({
    "related_to",
})

# Internal self-observation edges — used by the self-model plugin.
SELF_MODEL_EDGE_TYPES: frozenset[str] = frozenset({
    "self_observes", "self_promoted_to",
    "self_capable_of", "self_limited_by", "self_learned_from",
    "self_improves_at", "self_degrades_at",
    "self_uncertain_of", "self_covers",
})

# Procedural memory / goal-directed reasoning edges.
PROCEDURAL_EDGE_TYPES: frozenset[str] = frozenset({
    "compiled_from", "applies_to", "achieves",
    "sub_goal_of", "resolves_goal", "triggers_goal",
})

DEFAULT_EDGE_TYPES: frozenset[str] = (
    CAUSAL_EDGE_TYPES
    | MECHANISM_EDGE_TYPES
    | STRUCTURAL_EDGE_TYPES
    | TEMPORAL_EDGE_TYPES
    | ASSOCIATIVE_EDGE_TYPES
    | SELF_MODEL_EDGE_TYPES
    | PROCEDURAL_EDGE_TYPES
)

# Populate HYPOTHESIS_EDGE_TYPE_WEIGHTS now that the category sets exist.
# Used by hypothesis.find_novel_paths (0.5.1) to weight paths during
# extraction and to reject paths composed entirely of associative edges.
HYPOTHESIS_EDGE_TYPE_WEIGHTS = {
    **{t: 1.0 for t in CAUSAL_EDGE_TYPES},
    **{t: 1.0 for t in MECHANISM_EDGE_TYPES},
    **{t: 0.5 for t in STRUCTURAL_EDGE_TYPES},
    **{t: 0.5 for t in TEMPORAL_EDGE_TYPES},
    **{t: 0.2 for t in ASSOCIATIVE_EDGE_TYPES},
    **{t: 0.7 for t in SELF_MODEL_EDGE_TYPES},
    **{t: 0.7 for t in PROCEDURAL_EDGE_TYPES},
}

# Extraction-time prompt biasing (0.5.0)
# When EXTRACTION_BIAS_CAUSAL is true, the LLM is given a preference
# order putting causal/mechanism types ahead of associative ones, and
# `related_to` is documented as a last resort. When false, the prompt
# reverts to the pre-0.5.0 flat list — for benchmark reproducibility.
EXTRACTION_BIAS_CAUSAL = os.environ.get("NMEM_SYM_EXTRACTION_BIAS_CAUSAL", "1") == "1"

# When true, a triple proposing a causal edge type without a non-empty
# `mechanism` field is downgraded to `correlates_with` at parse time.
# Protects against LLMs satisfying the causal-bias prompt with
# unsupported claims. Default on.
EXTRACTION_REQUIRE_MECHANISM = os.environ.get("NMEM_SYM_EXTRACTION_REQUIRE_MECHANISM", "1") == "1"

# Optional pass-2 enrichment that revisits `related_to` triples and
# tries to upgrade them to causal/mechanism types via a focused LLM
# call. Doubles extraction cost, default off. Opt-in per deployment.
EXTRACTION_PASS2_ENRICH = os.environ.get("NMEM_SYM_EXTRACTION_PASS2_ENRICH", "0") == "1"

# Cap on concurrent LLM calls inside extract_triples_llm. The default
# extraction loop fan-outs one request per backend in each batch, but
# downstream code paths can call graph.extract() concurrently from
# multiple places (drive intent + ltm.saved hook + manual triggers),
# and a heavy prompt (post-0.5.0 causal-bias addendum) combined with
# many concurrent requests reliably blows up the backend's connection
# pool. Default 8 = generous for typical 1-3 backend setups; set to 0
# to disable the semaphore entirely.
EXTRACT_MAX_PARALLEL = int(os.environ.get("NMEM_SYM_EXTRACT_MAX_PARALLEL", "8"))

# ── Bridge operation cadences (host-driven) ─
# Previously BridgeConfig-only (hardcoded True); env-exposed so a host can gate all
# nmem-sym feature config uniformly from the environment. Defaults preserve the prior
# BridgeConfig defaults, so consumers that don't set these are byte-identical. BridgeConfig
# fields default from these (an explicit BridgeConfig(...) value still wins).
SEARCH_AUGMENTATION = os.environ.get("NMEM_SYM_SEARCH_AUGMENTATION", "1") == "1"
EXTRACT_ON_LTM_SAVED = os.environ.get("NMEM_SYM_EXTRACT_ON_LTM_SAVED", "1") == "1"
CLUSTER_ON_FULL_CYCLE = os.environ.get("NMEM_SYM_CLUSTER_ON_FULL_CYCLE", "1") == "1"
DREAMSTATE_ON_NIGHTLY = os.environ.get("NMEM_SYM_DREAMSTATE_ON_NIGHTLY", "1") == "1"
EMIT_CURIOSITY_FOR_HYPOTHESES = os.environ.get("NMEM_SYM_EMIT_CURIOSITY_FOR_HYPOTHESES", "1") == "1"
# Drive-loop tick cadence (seconds) — the host's drive_loop reads this.
DRIVE_TICK_SECONDS = float(os.environ.get("NMEM_SYM_DRIVE_TICK_SECONDS", "5.0"))
# Host gate for whether to instantiate the prediction plugin (the plugin itself is
# host-instantiated; this lets a host toggle it from the same env surface). Default off.
PREDICTION_ENABLED = os.environ.get("NMEM_SYM_PREDICTION_ENABLED", "0") == "1"

# LLM max_tokens budgets. Previously hard-coded — large source content
# (long-form articles, multi-paragraph LTM entries) overflowed the
# 2048 ceiling, truncating the JSON response mid-triple and producing
# parse errors. Deployments running on larger backends (8B-30B+ models
# with 8K+ output limits) can raise these. The defaults match the
# pre-config values so existing deployments see no behaviour change.
#
# Long-term: chunked multi-turn extraction would handle arbitrarily
# large content without raising the per-call ceiling. Configurable
# limits are the unblock for now; multi-turn is a 0.7.0 candidate
# if deployments still hit ceilings.
EXTRACT_MAX_TOKENS = int(os.environ.get("NMEM_SYM_EXTRACT_MAX_TOKENS", "2048"))
# Pass-2 enrichment (single-edge upgrade query) — intentionally small.
EXTRACT_ENRICH_MAX_TOKENS = int(
    os.environ.get("NMEM_SYM_EXTRACT_ENRICH_MAX_TOKENS", "256"))
PREDICTION_MAX_TOKENS = int(
    os.environ.get("NMEM_SYM_PREDICTION_MAX_TOKENS", "2048"))
# Hypothesis-shape LLM budgets. plausibility = path_bridge cascade
# (single hypothesis), abductive = candidate-causes list (up to ~5),
# shape = mechanistic/counterfactual/exception/analogical (single).
HYPOTHESIS_PLAUSIBILITY_MAX_TOKENS = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_PLAUSIBILITY_MAX_TOKENS", "512"))
HYPOTHESIS_ABDUCTIVE_MAX_TOKENS = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_TOKENS", "1024"))
HYPOTHESIS_SHAPE_MAX_TOKENS = int(
    os.environ.get("NMEM_SYM_HYPOTHESIS_SHAPE_MAX_TOKENS", "512"))
PROCEDURAL_ENRICH_MAX_TOKENS = int(
    os.environ.get("NMEM_SYM_PROCEDURAL_ENRICH_MAX_TOKENS", "512"))

# 0.7.0 Stage B — multi-turn extraction. Even with EXTRACT_MAX_TOKENS
# raised, truly large source content (long-form articles, aggregated
# LTM entries) will overflow any single-call output budget. Chunked
# multi-turn extraction is the durable fix: split content by
# paragraph, extract per chunk, combine results.
#
# Default off — deployments opt in once they've verified the
# behaviour on their content. The dedup responsibility stays with
# `upsert_edge`'s ON CONFLICT logic; overlapping chunks that produce
# the same triple twice cause the second write to increment
# groundedness, which is *good* signal that the fact appeared
# multiple times in the source.
EXTRACT_MULTI_TURN_ENABLED = os.environ.get(
    "NMEM_SYM_EXTRACT_MULTI_TURN_ENABLED", "0") == "1"
# Content shorter than this stays single-shot even when multi-turn is
# enabled. Sized so single-paragraph LTM entries and typical journal
# entries never chunk unnecessarily.
EXTRACT_CHUNK_THRESHOLD_CHARS = int(
    os.environ.get("NMEM_SYM_EXTRACT_CHUNK_THRESHOLD_CHARS", "6000"))
# Target chars per chunk. Paragraphs are grouped greedily until the
# next paragraph would exceed this. Pathological single paragraphs
# above the cap get sentence-boundary split as a last resort.
EXTRACT_CHUNK_MAX_CHARS = int(
    os.environ.get("NMEM_SYM_EXTRACT_CHUNK_MAX_CHARS", "3000"))
