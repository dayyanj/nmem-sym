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

# Entity resolution
MERGE_THRESHOLD = 0.90
ALIAS_THRESHOLD = 0.80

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
})
