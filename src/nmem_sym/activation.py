"""
Spreading Activation Engine

Given a query, finds matching nodes via vector similarity, then traverses
edges with threshold-gated spreading activation.

Supports two modes via ActivationParams:
- QUERY_PARAMS: fast, conservative (default — for real-time queries)
- EXPLORATION_PARAMS: deep, permissive (for dreamstate exploration)

Usage:
    python -m nmem_sym.activation "metformin safety" "Friday discharge"
"""
import argparse
import asyncio
import json
import logging
import math
import time
from dataclasses import dataclass, field

import asyncpg

from nmem_sym import config
from nmem_sym.plasticity import record_traversal, record_coactivations
from nmem_sym.viz_events import viz_emit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ── Activation parameters ───────────────────────────────────

@dataclass(frozen=True)
class ActivationParams:
    """Tunable parameters for a single activation run."""
    max_hops: int = config.MAX_HOPS
    decay_factor: float = config.DECAY_FACTOR
    max_activated_nodes: int = config.MAX_ACTIVATED_NODES
    timeout_ms: int = config.TIMEOUT_MS
    seed_top_k: int = config.SEED_TOP_K
    min_seed_similarity: float = config.MIN_SEED_SIMILARITY
    threshold_scale: float = 1.0  # multiplier on firing_threshold (<1 = more permissive)
    edge_type_filter: frozenset[str] | None = None  # restrict traversal to these edge types
    interventional: bool = False  # abductive heuristic: drop seeds that are causal targets of other
    #   seeds from the frontier (cleaner candidate-cause list for _run_abductive). NOT Pearl's do(X).
    do_operator: bool = False     # T018: TRUE Pearl do(X) for predict_causal(mode="do") — seed ONLY
    #   the intervention node (closest to the query) so effects = its causal descendants alone.
    # T032: traverse edges BACKWARD (along incoming edges) instead of forward. With a causal
    # edge filter this walks from an effect to its UPSTREAM CAUSES — i.e. the prerequisites of a
    # goal, not its downstream consequences. Default False = every existing caller is byte-identical.
    reverse: bool = False


QUERY_PARAMS = ActivationParams()

EXPLORATION_PARAMS = ActivationParams(
    max_hops=config.EXPLORATION_MAX_HOPS,
    decay_factor=config.EXPLORATION_DECAY_FACTOR,
    max_activated_nodes=config.EXPLORATION_MAX_NODES,
    timeout_ms=config.EXPLORATION_TIMEOUT_MS,
    threshold_scale=config.EXPLORATION_THRESHOLD_SCALE,
)


# ── Data classes ────────────────────────────────────────────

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


# ── Core functions ──────────────────────────────────────────

async def find_seed_nodes(pool: asyncpg.Pool, query_embedding: list[float], top_k: int = None) -> list[dict]:
    """Find initial nodes via vector similarity, weighted by relative groundedness.

    Composite score: similarity * (1 + ln(groundedness) / ln(max_groundedness))

    Two-stage so the ANN (HNSW) index is usable: stage 1 is a pure
    nearest-neighbour prefilter (ORDER BY embedding <=> q LIMIT n — the only
    form pgvector can serve from the index); stage 2 re-ranks that candidate
    pool by the groundedness-weighted composite. A composite ORDER BY forces a
    full-table embedding seq scan (all ~22k vectors every call), so we never
    order the base table by it. The groundedness factor only mildly reperturbs
    the pure-similarity order (1..2x), so top_k * SEED_CANDIDATE_MULT candidates
    comfortably recover the true weighted top_k.
    """
    top_k = top_k or config.SEED_TOP_K
    candidate_pool = max(top_k * config.settings.seed_candidate_mult, top_k)
    rows = await pool.fetch(
        """
        WITH graph_stats AS (
            SELECT GREATEST(MAX(groundedness), 2) AS max_g
            FROM symbol_nodes
            WHERE NOT archived
        ),
        candidates AS (
            -- Stage 1: ANN prefilter — HNSW-usable (ORDER BY embedding <=> q).
            SELECT n.id, n.label, n.node_type, n.firing_threshold, n.salience,
                   n.groundedness, n.embedding <=> $1::vector AS cos_dist
            FROM symbol_nodes n
            WHERE NOT n.archived AND n.embedding IS NOT NULL
            ORDER BY n.embedding <=> $1::vector
            LIMIT $3
        )
        SELECT c.id, c.label, c.node_type, c.firing_threshold, c.salience, c.groundedness,
               1 - c.cos_dist AS similarity,
               (1 - c.cos_dist)
                 * (1.0 + ln(GREATEST(c.groundedness, 1)) / ln(gs.max_g)) AS weighted_score
        FROM candidates c, graph_stats gs
        ORDER BY weighted_score DESC
        LIMIT $2
        """,
        json.dumps(query_embedding),
        top_k,
        candidate_pool,
    )
    return [
        {**dict(r), "similarity": r["weighted_score"]}
        for r in rows
    ]


async def get_outgoing_edges(
    pool: asyncpg.Pool,
    node_ids: list[int],
    edge_type_filter: frozenset[str] | None = None,
) -> list[dict]:
    """Get outgoing edges from a set of nodes, myelinated first.

    When edge_type_filter is set, only edges of those types are returned.
    """
    if edge_type_filter:
        rows = await pool.fetch(
            """
            SELECT e.id, e.source_id, e.target_id, e.edge_type, e.weight,
                   e.ltp_score, e.myelinated, e.confidence,
                   e.somatic_marker,
                   n.label AS target_label, n.node_type AS target_type,
                   n.firing_threshold AS target_threshold,
                   n.salience AS target_salience
            FROM symbol_edges e
            JOIN symbol_nodes n ON n.id = e.target_id
            WHERE e.source_id = ANY($1) AND NOT n.archived
              AND e.edge_type = ANY($2)
            ORDER BY e.myelinated DESC, e.weight DESC
            """,
            node_ids,
            list(edge_type_filter),
        )
    else:
        rows = await pool.fetch(
            """
            SELECT e.id, e.source_id, e.target_id, e.edge_type, e.weight,
                   e.ltp_score, e.myelinated, e.confidence,
                   e.somatic_marker,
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


async def get_incoming_edges(
    pool: asyncpg.Pool,
    node_ids: list[int],
    edge_type_filter: frozenset[str] | None = None,
) -> list[dict]:
    """Get INCOMING edges to a set of nodes, myelinated first — the mirror of
    :func:`get_outgoing_edges` for reverse (backward-chaining) traversal (T032).

    The row shape is IDENTICAL to get_outgoing_edges so spread_activation's loop is unchanged:
    the far node (the edge's SOURCE — an upstream cause) is exposed under the ``target_*`` keys
    and as ``target_id``, and the frontier node (the edge's real TARGET) as ``source_id``. So the
    algorithm still reads ``target_id`` as "the next node to activate" and ``source_id`` as "the
    parent it came from" — it just now flows effect→cause instead of cause→effect.
    """
    swap = ("e.target_id AS source_id, e.source_id AS target_id, e.edge_type, e.weight, "
            "e.id, e.ltp_score, e.myelinated, e.confidence, e.somatic_marker, "
            "n.label AS target_label, n.node_type AS target_type, "
            "n.firing_threshold AS target_threshold, n.salience AS target_salience")
    if edge_type_filter:
        rows = await pool.fetch(
            f"""
            SELECT {swap}
            FROM symbol_edges e
            JOIN symbol_nodes n ON n.id = e.source_id
            WHERE e.target_id = ANY($1) AND NOT n.archived
              AND e.edge_type = ANY($2)
            ORDER BY e.myelinated DESC, e.weight DESC
            """,
            node_ids,
            list(edge_type_filter),
        )
    else:
        rows = await pool.fetch(
            f"""
            SELECT {swap}
            FROM symbol_edges e
            JOIN symbol_nodes n ON n.id = e.source_id
            WHERE e.target_id = ANY($1) AND NOT n.archived
            ORDER BY e.myelinated DESC, e.weight DESC
            """,
            node_ids,
        )
    return [dict(r) for r in rows]


def _safe_observe(observer, method: str, *args):
    """Call an observer method with crash isolation. Never raises."""
    try:
        fn = getattr(observer, method, None)
        if fn:
            fn(*args)
    except Exception:
        pass  # observer failures never propagate to activation


def _somatic_modulation(marker: float) -> float:
    """Modulate signal strength by somatic marker.

    Neutral at 0 (returns 1.0), amplifies at +1 (~1.9), dampens at -1 (~0.1).
    Based on Damasio's somatic marker hypothesis: edges tagged with past
    outcome signals influence future activation strength.
    """
    return 2.0 / (1.0 + math.exp(-3.0 * marker))


async def _merge_extra_seeds(pool, seeds, extra_seed_ids, p):
    """Union trajectory-provided seed node-ids into the query-derived seeds (T13x active
    memory). Fetched nodes get a fixed synthetic similarity (≥ the seed cutoff) so they
    actually seed activation; query seeds are never overridden (dedup by id), and archived
    or missing ids are silently skipped. Fail-open: any error returns the seeds unchanged."""
    try:
        have = {s["id"] for s in seeds}
        want = [int(i) for i in extra_seed_ids if i is not None and int(i) not in have]
        if not want:
            return seeds
        sim = max(p.min_seed_similarity, 0.85)
        rows = await pool.fetch(
            """SELECT id, label, node_type, salience FROM symbol_nodes
               WHERE id = ANY($1::bigint[]) AND NOT archived""",
            want,
        )
        for r in rows:
            seeds.append({
                "id": r["id"], "label": r["label"], "node_type": r["node_type"],
                "salience": r["salience"], "similarity": sim,
            })
    except Exception as e:  # noqa: BLE001 — trajectory seeding is additive, never a blocker
        log.debug("extra-seed merge failed (fail-open): %s", e)
    return seeds


async def spread_activation(
    pool: asyncpg.Pool,
    query_embedding: list[float],
    query_text: str,
    params: ActivationParams | None = None,
    skip_plasticity: bool = False,
    observer=None,
    extra_seed_ids: list[int] | None = None,
) -> ActivationResult:
    """Spreading activation from seed nodes through the symbol graph.

    Args:
        params: Activation parameters. Defaults to QUERY_PARAMS (fast, conservative).
                Use EXPLORATION_PARAMS for dreamstate deep exploration.
        skip_plasticity: If True, skip recording traversals and coactivations.
                         Used by prediction plugin to avoid inflating counts.
        observer: Optional ActivationObserver for metacognitive self-observation.
                  Observer failures are isolated — they never crash activation.
        extra_seed_ids: T13x active memory. Trajectory node-ids (goals / open-prediction
                  outcomes / recent events) to UNION into the query-derived seeds, so
                  activation spreads from where the agent is GOING, not just the query
                  text. None → byte-identical to the query-only path.
    """
    p = params or QUERY_PARAMS
    t0 = time.monotonic()
    seeds = await find_seed_nodes(pool, query_embedding, top_k=p.seed_top_k)
    if extra_seed_ids:
        seeds = await _merge_extra_seeds(pool, seeds, extra_seed_ids, p)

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
        if s["similarity"] < p.min_seed_similarity:
            continue
        node = ActivatedNode(
            id=s["id"], label=s["label"], node_type=s["node_type"],
            activation=s["similarity"] * s["salience"],
            hop=0, path=[s["id"]],
        )
        activated[s["id"]] = node

    seed_nodes = list(activated.values())
    for sn in seed_nodes:
        await viz_emit('activation.seed', {
            'node_id': sn.id, 'label': sn.label,
            'node_type': sn.node_type, 'similarity': sn.activation,
        })
    total_edges_traversed = 0
    hops_reached = 0
    frontier = list(activated.keys())

    # T032: reverse traversal walks incoming edges (effect→cause) instead of outgoing.
    edge_fetcher = get_incoming_edges if p.reverse else get_outgoing_edges

    # Abductive heuristic (interventional, NOT Pearl do): remove seeds that are causal targets of
    # other seeds from the frontier — a cleaner candidate-cause list for _run_abductive's LLM. Kept
    # as-is for that caller; predict_causal's true do() is the do_operator branch below. (Inapplicable
    # to reverse traversal, whose whole purpose is to follow incoming edges.)
    if p.interventional and not p.reverse and len(activated) > 1:
        seed_ids = list(activated.keys())
        confounded = await pool.fetch(
            """SELECT DISTINCT target_id FROM symbol_edges
               WHERE source_id = ANY($1) AND target_id = ANY($1)""",
            seed_ids,
        )
        confounded_ids = {r["target_id"] for r in confounded}
        if confounded_ids:
            frontier = [sid for sid in frontier if sid not in confounded_ids]
            log.info("  interventional: removed %d confounded seeds from frontier", len(confounded_ids))

    # T018/PRED-003 — TRUE Pearl do(X): "what does X cause?" is answered by the causal DESCENDANTS of
    # the SINGLE intervention node, so seed ONLY that node and let the (causal-filtered, via
    # p.edge_type_filter) forward traversal find its effects. Because no other seed propagates, every
    # confounding leak is structurally impossible: a confounder (a causal ancestor of X) or any node
    # not caused by X is not a descendant of X → absent (no U→W backdoor credited to X); a mediator M
    # is reached ONLY via X→… — correct causal path, firing-threshold gated, never re-rooted through a
    # sibling seed Z→M. The intervention = the node closest to the query by RAW cosine, queried
    # DIRECTLY (so find_seed_nodes' groundedness-weighted top_k truncation can't move the anchor, and
    # salience/groundedness gains can't reorder it). (Pre-T018 removed the causal TARGET seeds instead
    # — dropping the intervention's OWN effects.) Inapplicable to reverse traversal.
    if p.do_operator and not p.reverse:
        iv = await pool.fetchrow(
            """SELECT id, label, node_type, salience,
                      1 - (embedding <=> $1::vector) AS similarity
               FROM symbol_nodes
               WHERE NOT archived AND embedding IS NOT NULL
               ORDER BY embedding <=> $1::vector
               LIMIT 1""",
            json.dumps(query_embedding),
        )
        # Respect the same relevance cutoff as ordinary seeding: if nothing clears
        # min_seed_similarity there is no node the action is actually ABOUT, so do() has no
        # intervention → empty (never fabricate effects for an unrelated anchor).
        if iv is not None and iv["similarity"] >= p.min_seed_similarity:
            node = ActivatedNode(
                id=iv["id"], label=iv["label"], node_type=iv["node_type"],
                activation=iv["similarity"] * iv["salience"], hop=0, path=[iv["id"]],
            )
            activated = {iv["id"]: node}
            seed_nodes = [node]
            frontier = [iv["id"]]
            log.info("  do-operator: intervention = node %d (%s) — effects = its causal descendants",
                     iv["id"], iv["label"])
        else:
            activated, seed_nodes, frontier = {}, [], []

    for hop in range(1, p.max_hops + 1):
        elapsed_ms = (time.monotonic() - t0) * 1000
        if elapsed_ms >= p.timeout_ms:
            log.info(f"  Timeout at hop {hop} ({elapsed_ms:.1f}ms)")
            return ActivationResult(
                query=query_text, seed_nodes=seed_nodes,
                activated_nodes=list(activated.values()),
                total_nodes=len(activated), total_edges_traversed=total_edges_traversed,
                elapsed_ms=elapsed_ms, hops_reached=hops_reached,
                budget_exhausted=False, timeout_hit=True,
            )

        if len(activated) >= p.max_activated_nodes or not frontier:
            break

        edges = await edge_fetcher(pool, frontier, edge_type_filter=p.edge_type_filter)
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
            signal = parent.activation * e["weight"] * p.decay_factor
            if e["myelinated"]:
                signal *= 1.5
            # Somatic marker modulation: edges with negative markers (past failures)
            # dampen signal; positive markers (past successes) amplify.
            if config.settings.self_model_somatic_markers:
                raw_marker = e.get("somatic_marker")
                marker = float(raw_marker) if raw_marker is not None else 0.0
                if marker != 0.0:  # explicit != comparison (0.0 is falsy in Python)
                    signal *= _somatic_modulation(marker)
            if observer:
                _safe_observe(observer, 'on_edge_signal', e["id"], e["source_id"], target_id, signal, hop)
            pending.setdefault(target_id, 0.0)
            pending[target_id] += signal
            pending_info.setdefault(target_id, []).append(e)

        new_frontier = []
        for target_id, total_activation in pending.items():
            if len(activated) >= p.max_activated_nodes:
                break
            info = pending_info[target_id]
            threshold = info[0]["target_threshold"] * p.threshold_scale
            if observer:
                _safe_observe(
                    observer, 'on_node_evaluated',
                    target_id, info[0]["target_label"], info[0]["target_type"],
                    total_activation, threshold, total_activation >= threshold, hop,
                )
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
                await viz_emit('activation.fired', {
                    'node_id': target_id, 'label': node.label,
                    'node_type': node.node_type, 'activation': total_activation,
                    'hop': hop, 'edge_ids': [e['id'] for e in info],
                })
                log.info(
                    f"    Hop {hop}: [{node.label}] activation={total_activation:.3f} "
                    f"(threshold={threshold:.3f}) via {[e['edge_type'] for e in info]}"
                )

        # Dead-end detection: frontier nodes that produced no children
        if observer:
            try:
                parents_of_new = {e["source_id"] for tid in new_frontier for e in pending_info.get(tid, [])}

                # Pre-index pending_info by source_id for O(1) lookup (fixes O(n²) issue)
                source_to_targets: dict[int, list[int]] = {}
                for tid, info_list in pending_info.items():
                    for e in info_list:
                        source_to_targets.setdefault(e["source_id"], []).append(tid)

                for fid in frontier:
                    if fid not in parents_of_new and fid in activated:
                        anode = activated[fid]
                        # Gather sub-threshold targets via pre-indexed lookup (O(1))
                        sub_thresh = []
                        for tid in source_to_targets.get(fid, []):
                            if tid not in activated and tid in pending:
                                t_info = pending_info[tid][0]
                                t_thresh = t_info["target_threshold"] * p.threshold_scale
                                sub_thresh.append({
                                    'node_id': tid,
                                    'label': t_info["target_label"],
                                    'signal': round(pending[tid], 4),
                                    'threshold': round(t_thresh, 4),
                                    'margin': round(pending[tid] - t_thresh, 4),
                                })
                                if len(sub_thresh) >= 5:
                                    break

                        outgoing = sum(1 for e in edges if e["source_id"] == fid)
                        _safe_observe(
                            observer, 'on_dead_end',
                            fid, anode.label, anode.node_type, anode.hop,
                            anode.activation, outgoing, sub_thresh,
                        )

                _safe_observe(observer, 'on_hop_complete', hop, len(new_frontier), len(activated))
            except Exception:
                pass  # entire dead-end detection is non-critical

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
    if not skip_plasticity:
        await record_traversal(pool, all_edge_ids, all_node_ids)
        await record_coactivations(pool, all_node_ids)

    return ActivationResult(
        query=query_text, seed_nodes=seed_nodes,
        activated_nodes=list(activated.values()),
        total_nodes=len(activated), total_edges_traversed=total_edges_traversed,
        elapsed_ms=elapsed_ms, hops_reached=hops_reached,
        budget_exhausted=len(activated) >= p.max_activated_nodes,
        timeout_hit=False,
        traversed_edge_ids=all_edge_ids,
        activated_node_ids=all_node_ids,
    )


# ── Formatting ──────────────────────────────────────────────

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
    """Format activated symbols as LLM context, with relevance filtering."""
    if not result.activated_nodes:
        return ""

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


def render_reasoning_paths(
    result: ActivationResult,
    max_paths: int = 5,
    max_len: int = 200,
) -> str:
    """Render the top causal/temporal PATHS through the activated subgraph as reasoning
    chains — "X --causes--> Y --prevents--> Z" — not just the flat concept list that
    format_symbol_context produces. A path carries the *reasoning* (the mechanism linking
    concepts) that a node list drops. Only paths that traverse at least one causal or
    temporal edge are surfaced (associative-only walks are noise); they're ranked by how
    much reasoning they carry, then depth, then activation. Returns '' when nothing
    qualifies. Pure over the activation result — no DB, no I/O."""
    if max_paths <= 0:
        return ""
    from nmem_sym.config import CAUSAL_EDGE_TYPES, TEMPORAL_EDGE_TYPES
    reasoning_types = set(CAUSAL_EDGE_TYPES) | set(TEMPORAL_EDGE_TYPES)
    by_id = {n.id: n for n in result.activated_nodes}

    # Sort key is an explicit tuple — most reasoning edges, then depth, then activation —
    # so an unbounded accumulated activation can't outrank a longer causal chain.
    scored: list[tuple[tuple[int, int, float], str]] = []
    for node in result.activated_nodes:
        if node.hop < 1 or len(node.path) < 2:
            continue
        segs: list[tuple[str, str]] = []
        reasoning_edges = 0
        ok = True
        for i in range(len(node.path) - 1):
            src, tgt = by_id.get(node.path[i]), by_id.get(node.path[i + 1])
            if src is None or tgt is None:
                ok = False
                break
            # .get so a malformed edges_in entry (missing edge_type) is a clean skip, not a
            # KeyError that would discard EVERY path via the call-site guard.
            et = next((e.get("edge_type") for e in tgt.edges_in
                       if e.get("source_id") == node.path[i]), None)
            if et is None:
                ok = False
                break
            if et in reasoning_types:
                reasoning_edges += 1
            segs.append((src.label, et))
        if not ok or not segs or reasoning_edges == 0:
            continue
        chain = " ".join(f"{lbl} --{et}-->" for lbl, et in segs) + f" {node.label}"
        scored.append(((reasoning_edges, node.hop, node.activation), chain[:max_len]))

    if not scored:
        return ""
    scored.sort(key=lambda x: x[0], reverse=True)
    seen: set[str] = set()
    lines: list[str] = []
    for _, chain in scored:
        if chain in seen:
            continue
        seen.add(chain)
        lines.append(f"- {chain}")
        if len(lines) >= max_paths:
            break
    return ("Reasoning paths (how these connect — weigh, don't assume):\n"
            + "\n".join(lines)) if lines else ""


# ── CLI ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Spreading activation over symbol graph")
    parser.add_argument("queries", nargs="+", help="Query strings")
    parser.add_argument("--db-dsn", type=str, help="Database DSN")
    parser.add_argument("--explore", action="store_true", help="Use exploration params (deeper, slower)")
    args = parser.parse_args()

    dsn = args.db_dsn or config.settings.db_dsn
    if not dsn:
        parser.error("--db-dsn required (or set NMEM_SYM_DB_DSN)")

    p = EXPLORATION_PARAMS if args.explore else QUERY_PARAMS

    async def _run():
        pool = await asyncpg.create_pool(dsn)
        from nmem_sym.embedding import default_embedder
        embedder = default_embedder(config.settings.embed_model)
        for query in args.queries:
            log.info(f'\nActivating: "{query}" ({"exploration" if args.explore else "query"} mode)')
            emb = embedder.embed(query)
            result = await spread_activation(pool, emb, query, params=p)
            print(format_result(result))
        await pool.close()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
