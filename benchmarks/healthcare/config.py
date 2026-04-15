"""
Healthcare domain configuration for nmem-sym benchmarks.

Edge types specific to clinical/medical knowledge graphs.
"""

# Infrastructure (our local benchmark setup)
DB_DSN = "postgresql://nmem_bench:nmem_bench@localhost:5435/healthcare_bench"
VLLM_BACKENDS = [
    "http://192.168.68.11:8100/v1",   # RTX 4090
    "http://192.168.68.68:8001/v1",   # RTX 3090-A
    "http://192.168.68.68:8002/v1",   # RTX 3090-B
]
VLLM_MODEL = "Qwen/Qwen3-14B-AWQ"

# Healthcare-specific edge types (extend the generic defaults)
HEALTHCARE_EDGE_TYPES: set[str] = {
    "treats", "inhibits", "activates", "contraindicates",
    "interacts_with", "side_effect_of", "prescribed_for",
    "diagnosed_with", "presents_with", "replaces", "recalled",
    "prescribed", "discontinued", "switched_to", "blocked",
    "readmitted", "discharged",
}

DOMAIN = "healthcare"
