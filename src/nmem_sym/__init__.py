"""
nmem-sym — Symbolic Cognition: Associative Reasoning for AI Agents

Layer 3 companion to nmem. Extracts a typed knowledge graph from memory
entries, then uses spreading activation to surface connections the LLM
would not find from unstructured context alone.

Domain-agnostic: supply your own edge types and domain hint.
"""
__version__ = "0.5.0.2"

from nmem_sym.api import SymbolGraph
from nmem_sym.activation import ActivatedNode, ActivationResult, ActivationParams
from nmem_sym.bridge import SymbolBridge, BridgeConfig, BridgeStats
from nmem_sym.dreamstate import DreamstateStats
from nmem_sym.prediction import (
    PredictionPlugin, PredictionConfig, PredictionResult,
    PredictedOutcome, PredictionDelta, GroundingStats, Deliberation,
    CausalReasoning,
)

__all__ = [
    "SymbolGraph", "ActivatedNode", "ActivationResult", "ActivationParams",
    "SymbolBridge", "BridgeConfig", "BridgeStats", "DreamstateStats",
    "PredictionPlugin", "PredictionConfig", "PredictionResult",
    "PredictedOutcome", "PredictionDelta", "GroundingStats", "Deliberation",
    "CausalReasoning",
]
