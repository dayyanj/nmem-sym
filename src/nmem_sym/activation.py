"""
Spreading Activation Engine

Given a query, finds matching nodes via vector similarity, then traverses
edges with threshold-gated spreading activation.

Hard limits: max 50 nodes, 3 hops, 100ms timeout.

Usage:
    python -m nmem_sym.activation "metformin safety" "Friday discharge"
"""
import argparse
import asyncio
import json
import logging
import time
from dataclasses import dataclass, field

import asyncpg
from sentence_transformers import SentenceTransformer

from nmem_sym import config
from nmem_sym.plasticity import record_traversal, record_coactivations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


@dataclass
class ActivatedNode:
    id: int
    label: str
    node_type: str
    activation: float
    hop: int
    path: list[int] = field(default_factory=list)
    edges_in: list[dict] = field(default_factory=list)


@dataclass
class ActivationResult:
    query: str
    seed_nodes: list[ActivatedNode]
    activated_nodes: list[ActivatedNode]
    total_nodes: int
    total_edges_traversed: int
    elapsed_ms: float
    hops_reached: int
    budget_exhausted: bool
    timeout_hit: bool
    traversed_edge_ids: list[int] = field(default_factory=list)
    activated_node_ids: list[int] = field(default_factory=list)


async def find_seed_nodes(pool: asyncpg.Pool, query_embedding: list[float], top_k: int = None) -> list[dict]:
    """Find initial nodes via vector similarity, weighted by relative groundedness.

    Composite score: similarity * (1 + ln(groundedness) / ln(max_groundedness))
    - At groundedness=1 (minimum): boost = 1.0 (no change)
    - At groundedness=max: boost = 2.0 (double)
    - Logarithmic: diminishing returns, no outlier domination
    - Scales with graph size via max_groundedness denominator
    """
    top_k = top_k or config.SEED_TOP_K
    rows = await pool.fetch(
        """
        WITH graph_stats AS (
            SELECT GREATEST(MAX(groundedness), 2) AS max_g
            FROM symbol_nodes
            WHERE NOT archived
        )
        SELECT n.id, n.label, n.node_type, n.firing_threshold, n.salience, n.groundedness,
               1 - (n.embedding <=> $1::vector) AS similarity,
               (1 - (n.embedding <=> $1::vector))
                 * (1.0 + ln(GREATEST(n.groundedness, 1)) / ln(gs.max_g)) AS weighted_score
        FROM symbol_nodes n, graph_stats gs
        WHERE NOT n.archived AND n.embedding IS NOT NULL
        ORDER BY weighted_score DESC
        LIMIT $2
        """,
        json.dumps(query_embedding),
        top_k,
    )
    return [
        {**dict(r), "similarity": r["weighted_score"]}
        for r in rows
    ]


async def get_outgoing_edges(pool: asyncpg.Pool, node_ids: list[int]) -> list[dict]:
    """Get outgoing edges from a set of nodes, myelinated first."""
    rows = await pool.fetch(
        """
        SELECT e.id, e.source_id, e.target_id, e.edge_type, e.weight,
               e.ltp_score, e.myelinated, e.confidence,
               n.label AS target_label, n.node_type AS target_type,
               n.firing_threshold AS target_threshold,
               n.salience AS target_salience
        FROM symbol_edges e
        JOIN symbol_nodes n ON n.id = e.target_id
        WHERE e.source_id = ANY($1) AND NOT n.archived
        ORDER BY e.myelinated DESC, e.weight DESC
        """,
        node_ids,
    )
    return [dict(r) for r in rows]


async def spread_activation(
    pool: asyncpg.Pool,
    query_embedding: list[float],
    query_text: str,
) -> ActivationResult:
    """Spreading activation from seed nodes through the symbol graph."""
    t0 = time.monotonic()
    seeds = await find_seed_nodes(pool, query_embedding)

    if not seeds:
        return ActivationResult(
            query=query_text, seed_nodes=[], activated_nodes=[],
            total_nodes=0, total_edges_traversed=0, elapsed_ms=0,
            hops_reached=0, budget_exhausted=False, timeout_hit=False,
        )

    seed_desc = [(s['label'], round(s['similarity'], 3)) for s in seeds]
    log.info(f"  Seeds: {seed_desc}")

    activated: dict[int, ActivatedNode] = {}
    for s in seeds:
        if s["similarity"] < config.MIN_SEED_SIMILARITY:
            continue
        node = ActivatedNode(
            id=s["id"], label=s["label"], node_type=s["node_type"],
            activation=s["similarity"] * s["salience"],
            hop=0, path=[s["id"]],
        )
        activated[s["id"]] = node

    seed_nodes = list(activated.values())
    total_edges_traversed = 0
    hops_reached = 0
    frontier = list(activated.keys())

    for hop in range(1, config.MAX_HOPS + 1):
        elapsed_ms = (time.monotonic() - t0) * 1000
        if elapsed_ms >= config.TIMEOUT_MS:
            log.info(f"  Timeout at hop {hop} ({elapsed_ms:.1f}ms)")
            return ActivationResult(
                query=query_text, seed_nodes=seed_nodes,
                activated_nodes=list(activated.values()),
                total_nodes=len(activated), total_edges_traversed=total_edges_traversed,
                elapsed_ms=elapsed_ms, hops_reached=hops_reached,
                budget_exhausted=False, timeout_hit=True,
            )

        if len(activated) >= config.MAX_ACTIVATED_NODES or not frontier:
            break

        edges = await get_outgoing_edges(pool, frontier)
        total_edges_traversed += len(edges)

        pending: dict[int, float] = {}
        pending_info: dict[int, list[dict]] = {}

        for e in edges:
            target_id = e["target_id"]
            if target_id in activated:
                continue
            parent = activated.get(e["source_id"])
            if not parent:
                continue
            signal = parent.activation * e["weight"] * config.DECAY_FACTOR
            if e["myelinated"]:
                signal *= 1.5
            pending.setdefault(target_id, 0.0)
            pending[target_id] += signal
            pending_info.setdefault(target_id, []).append(e)

        new_frontier = []
        for target_id, total_activation in pending.items():
            if len(activated) >= config.MAX_ACTIVATED_NODES:
                break
            info = pending_info[target_id]
            threshold = info[0]["target_threshold"]
            if total_activation >= threshold:
                node = ActivatedNode(
                    id=target_id,
                    label=info[0]["target_label"],
                    node_type=info[0]["target_type"],
                    activation=total_activation,
                    hop=hop,
                    path=activated[info[0]["source_id"]].path + [target_id],
                    edges_in=[{
                        "edge_id": e["id"], "source_id": e["source_id"],
                        "edge_type": e["edge_type"], "weight": e["weight"],
                    } for e in info if e["source_id"] in activated],
                )
                activated[target_id] = node
                new_frontier.append(target_id)
                log.info(
                    f"    Hop {hop}: [{node.label}] activation={total_activation:.3f} "
                    f"(threshold={threshold:.3f}) via {[e['edge_type'] for e in info]}"
                )

        frontier = new_frontier
        hops_reached = hop

    elapsed_ms = (time.monotonic() - t0) * 1000

    # Collect all traversed edge IDs and activated node IDs for plasticity
    all_edge_ids = []
    all_node_ids = list(activated.keys())
    for node in activated.values():
        for e in node.edges_in:
            if e.get("edge_id"):
                all_edge_ids.append(e["edge_id"])

    # Record traversals and coactivations (fire-and-forget)
    await record_traversal(pool, all_edge_ids, all_node_ids)
    await record_coactivations(pool, all_node_ids)

    return ActivationResult(
        query=query_text, seed_nodes=seed_nodes,
        activated_nodes=list(activated.values()),
        total_nodes=len(activated), total_edges_traversed=total_edges_traversed,
        elapsed_ms=elapsed_ms, hops_reached=hops_reached,
        budget_exhausted=len(activated) >= config.MAX_ACTIVATED_NODES,
        timeout_hit=False,
        traversed_edge_ids=all_edge_ids,
        activated_node_ids=all_node_ids,
    )


def format_result(result: ActivationResult) -> str:
    """Pretty-print an activation result."""
    lines = [
        f"\n{'='*60}",
        f'Query: "{result.query}"',
        f"{'='*60}",
        f"Seeds: {len(result.seed_nodes)}, Activated: {result.total_nodes}, "
        f"Edges traversed: {result.total_edges_traversed}",
        f"Hops: {result.hops_reached}, Time: {result.elapsed_ms:.1f}ms",
        f"Budget exhausted: {result.budget_exhausted}, Timeout: {result.timeout_hit}",
        "", "Activated subgraph:",
    ]
    by_hop: dict[int, list[ActivatedNode]] = {}
    for n in result.activated_nodes:
        by_hop.setdefault(n.hop, []).append(n)
    for hop in sorted(by_hop):
        nodes = sorted(by_hop[hop], key=lambda n: -n.activation)
        lines.append(f"\n  Hop {hop}:")
        for n in nodes:
            edge_desc = ""
            if n.edges_in:
                edge_desc = f" via {', '.join(e['edge_type'] for e in n.edges_in)}"
            lines.append(f"    [{n.label}] ({n.node_type}) activation={n.activation:.3f}{edge_desc}")
    return "\n".join(lines)


def format_symbol_context(
    result: ActivationResult,
    min_activation: float = 0.15,
    max_symbols: int = 10,
) -> str:
    """Format activated symbols as LLM context, with relevance filtering.

    Only includes non-seed nodes above min_activation threshold,
    capped at max_symbols to avoid context noise.
    """
    if not result.activated_nodes:
        return ""

    # Filter: non-seed, above threshold, sorted by activation
    candidates = [
        n for n in result.activated_nodes
        if n.hop > 0 and n.activation >= min_activation
    ]
    candidates.sort(key=lambda n: -n.activation)
    candidates = candidates[:max_symbols]

    if not candidates:
        return ""

    parts = ["[Symbol Graph — Associated Concepts]"]
    for node in candidates:
        edge_desc = ""
        if node.edges_in:
            edge_types = list(set(e["edge_type"] for e in node.edges_in))
            edge_desc = f" (relationship: {', '.join(edge_types)})"
        parts.append(f"- {node.label} ({node.node_type}){edge_desc}")

    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Spreading activation over symbol graph")
    parser.add_argument("queries", nargs="+", help="Query strings")
    parser.add_argument("--db-dsn", type=str, help="Database DSN")
    args = parser.parse_args()

    dsn = args.db_dsn or config.DB_DSN
    if not dsn:
        parser.error("--db-dsn required (or set NMEM_SYM_DB_DSN)")

    async def _run():
        pool = await asyncpg.create_pool(dsn)
        embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
        for query in args.queries:
            log.info(f'\nActivating: "{query}"')
            emb = embedder.encode(query).tolist()
            result = await spread_activation(pool, emb, query)
            print(format_result(result))
        await pool.close()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
