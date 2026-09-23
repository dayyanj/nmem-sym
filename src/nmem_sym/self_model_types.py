"""
Shared data types for the cognitive self-model.

Separated from self_model.py to avoid circular imports —
activation.py needs these types but self_model.py imports from activation.py.
"""
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class HopSignalTrace:
    """Signal strength data at one node during activation."""
    node_id: int
    hop: int
    incoming_signal: float          # total signal arriving at this node
    threshold: float                # firing_threshold * threshold_scale
    margin: float                   # incoming_signal - threshold (positive = fired)
    fired: bool                     # whether the node crossed threshold
    edge_contributions: list[dict] = field(default_factory=list)
    # Each: {edge_id: int, source_id: int, contribution: float}
    # T023: the fired node's type/label. on_node_evaluated already RECEIVES these; persisting them
    # into the trace JSONB (via asdict) is what lets procedural._extract_sequences build a non-empty
    # node_type_sequence — without them the compiler's pattern key was always empty and NO procedure
    # ever compiled from live reasoning. Defaulted so pre-T023 stored traces still deserialize.
    node_type: str = ""
    label: str = ""


@dataclass
class DeadEndNode:
    """A node that activated but had no outgoing edges that fired."""
    node_id: int
    label: str
    node_type: str
    hop: int
    activation: float
    outgoing_edge_count: int        # total outgoing edges examined
    sub_threshold_targets: list[dict] = field(default_factory=list)
    # Each: {node_id: int, label: str, signal: float, threshold: float, margin: float}


@dataclass
class ActivationTrace:
    """Full trace of one activation pass."""
    query: str
    traces: list[HopSignalTrace] = field(default_factory=list)
    dead_ends: list[DeadEndNode] = field(default_factory=list)
    path_diversity: float = 0.0     # entropy of signal distribution (0=concentrated, 1=diverse)
    hops_reached: int = 0
    total_nodes_evaluated: int = 0
    total_edges_evaluated: int = 0


@runtime_checkable
class ActivationObserver(Protocol):
    """Protocol for observing activation in real-time.

    Implementations receive callbacks during spread_activation() without
    modifying the activation logic. One fixed level of observation —
    the observer doesn't observe itself.
    """

    def on_edge_signal(
        self,
        edge_id: int,
        source_id: int,
        target_id: int,
        signal: float,
        hop: int,
    ) -> None:
        """Called for each edge signal computation."""
        ...

    def on_node_evaluated(
        self,
        node_id: int,
        label: str,
        node_type: str,
        total_signal: float,
        threshold: float,
        fired: bool,
        hop: int,
    ) -> None:
        """Called after a node's total signal is compared to threshold."""
        ...

    def on_dead_end(
        self,
        node_id: int,
        label: str,
        node_type: str,
        hop: int,
        activation: float,
        outgoing_count: int,
        sub_threshold: list[dict],
    ) -> None:
        """Called when a frontier node has no children in the next frontier."""
        ...

    def on_hop_complete(
        self,
        hop: int,
        frontier_size: int,
        activated_count: int,
    ) -> None:
        """Called at the end of each hop."""
        ...


class TraceCollector:
    """Default ActivationObserver implementation that builds an ActivationTrace.

    Used by the self-model to capture activation path data.
    """

    def __init__(self, query: str = ""):
        self.trace = ActivationTrace(query=query)
        self._edge_contributions: dict[int, list[dict]] = {}  # target_id → [{edge_id, source_id, contribution}]

    def on_edge_signal(self, edge_id, source_id, target_id, signal, hop):
        if target_id not in self._edge_contributions:
            self._edge_contributions[target_id] = []
        self._edge_contributions[target_id].append({
            'edge_id': edge_id,
            'source_id': source_id,
            'contribution': round(signal, 6),
        })
        self.trace.total_edges_evaluated += 1

    def on_node_evaluated(self, node_id, label, node_type, total_signal, threshold, fired, hop):
        contributions = self._edge_contributions.pop(node_id, [])
        self.trace.traces.append(HopSignalTrace(
            node_id=node_id,
            hop=hop,
            incoming_signal=round(total_signal, 6),
            threshold=round(threshold, 6),
            margin=round(total_signal - threshold, 6),
            fired=fired,
            edge_contributions=contributions,
            node_type=node_type,      # T023: persist so _extract_sequences can build the pattern key
            label=label,              # T023: kept for trace inspection / LLM enrichment
        ))
        self.trace.total_nodes_evaluated += 1

    def on_dead_end(self, node_id, label, node_type, hop, activation, outgoing_count, sub_threshold):
        self.trace.dead_ends.append(DeadEndNode(
            node_id=node_id,
            label=label,
            node_type=node_type,
            hop=hop,
            activation=round(activation, 6),
            outgoing_edge_count=outgoing_count,
            sub_threshold_targets=sub_threshold,
        ))

    def on_hop_complete(self, hop, frontier_size, activated_count):
        self.trace.hops_reached = max(self.trace.hops_reached, hop)
        # Flush orphaned edge contributions — nodes that received signal
        # but were never evaluated (sub-threshold, already activated, etc.)
        # This prevents unbounded memory growth during long activations.
        self._edge_contributions.clear()

    def compute_path_diversity(self, include_sub_threshold: bool = False):
        """Compute entropy of signal distribution across edges.

        High diversity = signal spread evenly across many edges.
        Low diversity = signal concentrated through few edges.

        Args:
            include_sub_threshold: If True, include contributions to
                nodes that didn't fire. This captures "explored widely
                but found few hits" patterns.
        """
        import math

        all_contributions = []
        for trace in self.trace.traces:
            if trace.fired or include_sub_threshold:
                for ec in trace.edge_contributions:
                    all_contributions.append(ec['contribution'])

        if not all_contributions:
            self.trace.path_diversity = 0.0
            return

        total = sum(all_contributions)
        if total <= 0:
            self.trace.path_diversity = 0.0
            return

        # Normalize to probabilities
        probs = [c / total for c in all_contributions if c > 0]

        # Shannon entropy, normalized to [0, 1]
        entropy = max(0.0, -sum(p * math.log2(p) for p in probs if p > 0))
        max_entropy = math.log2(len(probs)) if len(probs) > 1 else 1.0
        self.trace.path_diversity = round(entropy / max_entropy, 4) if max_entropy > 0 else 0.0


@dataclass
class AgentProfile:
    """Capability model for one agent, derived from graph attribution."""
    agent_id: str
    symbol_count: int = 0
    domain_strengths: dict[str, int] = field(default_factory=dict)
    ltm_access_count: int = 0
    trust_score: float = 0.0
