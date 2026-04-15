"""
Central configuration for nmem-sym.

All infrastructure endpoints and model settings live here.
Override via environment variables or pass directly to functions.
"""
import os

# Database
DB_DSN = os.environ.get(
    "NMEM_SYM_DB_DSN",
    "postgresql://nmem_bench:nmem_bench@localhost:5435/healthcare_bench",
)

# vLLM backends for triple extraction (round-robin)
VLLM_BACKENDS = [
    os.environ.get("NMEM_SYM_VLLM_0", "http://192.168.68.11:8100/v1"),
    os.environ.get("NMEM_SYM_VLLM_1", "http://192.168.68.68:8001/v1"),
    os.environ.get("NMEM_SYM_VLLM_2", "http://192.168.68.68:8002/v1"),
]
VLLM_MODEL = os.environ.get("NMEM_SYM_VLLM_MODEL", "Qwen/Qwen3-14B-AWQ")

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

# Entity resolution
MERGE_THRESHOLD = 0.90
ALIAS_THRESHOLD = 0.80

# Edge type taxonomy
VALID_EDGE_TYPES = {
    # Medical / clinical
    "treats", "causes", "inhibits", "activates", "contraindicates",
    "interacts_with", "side_effect_of", "prescribed_for",
    "diagnosed_with", "presents_with", "replaces", "recalled",
    # Temporal
    "temporal_before", "temporal_after", "concurrent_with",
    "supersedes", "preceded_by",
    # Structural
    "instance_of", "part_of", "subtype_of", "related_to",
    "correlates_with", "contradicts",
    # Agent / observation
    "observed_by", "reported_by", "confirmed_by", "disputed_by",
    # Causal
    "prevents", "increases_risk", "decreases_risk",
    "triggers", "resolves",
    # Actions
    "prescribed", "discontinued", "switched_to", "blocked",
    "readmitted", "discharged",
}
