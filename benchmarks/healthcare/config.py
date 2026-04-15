"""
Healthcare domain configuration for nmem-sym benchmarks.

Edge types specific to clinical/medical knowledge graphs.

Infrastructure settings are loaded from environment variables.
Copy benchmarks/healthcare/.env.example to .env and fill in your values.
"""
import os

from nmem_sym.config import _discover_backends

# Infrastructure — loaded from environment
DB_DSN = os.environ.get(
    "NMEM_SYM_DB_DSN",
    "postgresql://nmem_bench:nmem_bench@localhost:5435/healthcare_bench",
)
VLLM_BACKENDS = _discover_backends() or [
    os.environ.get("NMEM_SYM_VLLM_0", "http://localhost:8000/v1"),
]
VLLM_MODEL = os.environ.get("NMEM_SYM_VLLM_MODEL", "Qwen/Qwen3-14B-AWQ")

# Healthcare-specific edge types (extend the generic defaults)
HEALTHCARE_EDGE_TYPES: set[str] = {
    "treats", "inhibits", "activates", "contraindicates",
    "interacts_with", "side_effect_of", "prescribed_for",
    "diagnosed_with", "presents_with", "replaces", "recalled",
    "prescribed", "discontinued", "switched_to", "blocked",
    "readmitted", "discharged",
}

DOMAIN = "healthcare"
