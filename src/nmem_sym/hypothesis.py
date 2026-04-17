"""
Hypothesis Generator — Creative Inference via Graph Path Analysis

Three-stage cascade:
1. Find novel paths: multi-hop paths where endpoints lack a direct edge
2. Filter trivial: remove short, obvious, or redundant candidates
3. Score plausibility: LLM evaluates surviving candidates (expensive, only for survivors)

Most activations produce zero hypotheses. The cascade ensures LLM cost
is incurred only for genuinely novel multi-hop connections.
"""
import itertools
import json
import logging
import time
from dataclasses import dataclass, field

import asyncpg
import httpx

from nmem_sym import config

log = logging.getLogger(__name__)

PLAUSIBILITY_PROMPT = """\
You are evaluating whether a multi-hop connection in a knowledge graph suggests a plausible direct relationship.

Path through the graph:
{path_description}

Question: Is there a plausible direct relationship between [{start_label}] and [{end_label}]?

Score the plausibility from 0.0 (no connection) to 1.0 (clearly connected).
Respond with ONLY a JSON object: {{"score": 0.7, "explanation": "one sentence"}}"""


@dataclass
class HypothesisCandidate:
    path_node_ids: list[int]
    path_labels: list[str]
    path_edge_types: list[str]
    path_edge_ids: list[int]
    hop_count: int
    novelty_score: float = 0.0
    plausibility: float = 0.0
    confidence: float = 0.0
    description: str = ""


# ── Stage 1: Find novel paths ──────────────────────────────

async def find_novel_paths(
    pool: asyncpg.Pool,
    activated_nodes: list,  # list[ActivatedNode]
) -> list[HypothesisCandidate]:
    """Extract multi-hop paths from activation where endpoints have no direct edge.

    Novelty score: f(hop_count, inverse ltp_scores, inverse traversal_counts).
    Paths through myelinated edges are LESS novel (well-established).
    """
    # Build paths from activated nodes (hop > 0 have paths)
    candidates = []
    nodes_by_id = {n.id: n for n in activated_nodes}

    for node in activated_nodes:
        if node.hop < 2 or len(node.path) < 3:
            continue

        start_id = node.path[0]
        end_id = node.path[-1]
        if start_id == end_id:
            continue

        start = nodes_by_id.get(start_id)
        end = nodes_by_id.get(end_id)
        if not start or not end:
            continue

        # Collect edge info along the path
        edge_ids = []
        edge_types = []
        labels = []
        for nid in node.path:
            n = nodes_by_id.get(nid)
            labels.append(n.label if n else f"#{nid}")

        for n in activated_nodes:
            if n.id in node.path and n.edges_in:
                for e in n.edges_in:
                    if e.get("edge_id") and e["edge_id"] not in edge_ids:
                        edge_ids.append(e["edge_id"])
                        edge_types.append(e["edge_type"])

        candidates.append(HypothesisCandidate(
            path_node_ids=node.path,
            path_labels=labels,
            path_edge_types=edge_types,
            path_edge_ids=edge_ids,
            hop_count=node.hop,
        ))

    if not candidates:
        return []

    # Check which endpoint pairs already have a direct edge
    endpoint_pairs = [(c.path_node_ids[0], c.path_node_ids[-1]) for c in candidates]
    existing_edges = set()
    for start, end in endpoint_pairs:
        row = await pool.fetchval(
            "SELECT 1 FROM symbol_edges WHERE source_id = $1 AND target_id = $2 LIMIT 1",
            start, end,
        )
        if row:
            existing_edges.add((start, end))
        # Check reverse direction too
        row = await pool.fetchval(
            "SELECT 1 FROM symbol_edges WHERE source_id = $1 AND target_id = $2 LIMIT 1",
            end, start,
        )
        if row:
            existing_edges.add((start, end))

    # Filter out paths where endpoints already have a direct edge
    novel = []
    for c in candidates:
        pair = (c.path_node_ids[0], c.path_node_ids[-1])
        if pair in existing_edges:
            continue
        novel.append(c)

    # Score novelty using edge metadata
    if novel:
        for c in novel:
            await _score_novelty(pool, c)

    return novel


async def _score_novelty(pool: asyncpg.Pool, candidate: HypothesisCandidate):
    """Score novelty based on edge LTP scores and traversal counts.

    Higher novelty = lower LTP (less established), lower traversal count (less explored).
    """
    if not candidate.path_edge_ids:
        candidate.novelty_score = 0.5  # unknown edges, moderate novelty
        return

    rows = await pool.fetch(
        "SELECT ltp_score, traversal_count, myelinated FROM symbol_edges WHERE id = ANY($1)",
        candidate.path_edge_ids,
    )
    if not rows:
        candidate.novelty_score = 0.5
        return

    avg_ltp = sum(r["ltp_score"] for r in rows) / len(rows)
    avg_traversals = sum(r["traversal_count"] for r in rows) / len(rows)
    any_myelinated = any(r["myelinated"] for r in rows)

    # Novelty: inverse of establishment
    # Low LTP + low traversal = high novelty
    ltp_novelty = 1.0 - avg_ltp
    traversal_novelty = 1.0 / (1.0 + avg_traversals * 0.1)
    myelination_penalty = 0.5 if any_myelinated else 1.0

    candidate.novelty_score = round(
        ltp_novelty * 0.4 + traversal_novelty * 0.4 + (candidate.hop_count / 5.0) * 0.2,
        3,
    ) * myelination_penalty


# ── Stage 2: Filter trivial ────────────────────────────────

def filter_trivial(
    candidates: list[HypothesisCandidate],
    min_novelty: float | None = None,
) -> list[HypothesisCandidate]:
    """Remove trivial, low-novelty, and duplicate endpoint candidates."""
    threshold = min_novelty or config.HYPOTHESIS_MIN_NOVELTY
    seen_pairs: set[tuple[int, int]] = set()
    filtered = []

    for c in candidates:
        if c.novelty_score < threshold:
            continue

        # Deduplicate by endpoint pair
        pair = (c.path_node_ids[0], c.path_node_ids[-1])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        filtered.append(c)

    return filtered


# ── Stage 3: Score plausibility (LLM) ──────────────────────

async def score_plausibility(
    client: httpx.AsyncClient,
    candidates: list[HypothesisCandidate],
    backend_url: str,
    model: str,
    min_plausibility: float | None = None,
) -> list[HypothesisCandidate]:
    """LLM scores plausibility of surviving candidates.

    Only candidates above min_plausibility are returned. Candidates are
    ranked by novelty_score descending before the MAX_PER_ACTIVATION
    budget is applied, so the most novel paths are preferred over
    arbitrary ordering from the search.
    """
    # Use `is not None` — `0.0 or X` would short-circuit to X (0.0 is falsy)
    threshold = (
        min_plausibility if min_plausibility is not None
        else config.HYPOTHESIS_MIN_PLAUSIBILITY
    )
    scored = []

    # Pick the top-N most novel candidates for LLM scoring. Without this
    # sort, the slice takes whichever candidates happen to be first in
    # the search order, potentially discarding more interesting paths.
    ranked = sorted(candidates, key=lambda c: c.novelty_score, reverse=True)
    for c in ranked[:config.HYPOTHESIS_MAX_PER_ACTIVATION]:
        # Build path description
        parts = []
        for i, label in enumerate(c.path_labels):
            parts.append(f"[{label}]")
            if i < len(c.path_edge_types):
                parts.append(f" --{c.path_edge_types[i]}--> ")
        path_desc = "".join(parts)

        prompt = PLAUSIBILITY_PROMPT.format(
            path_description=path_desc,
            start_label=c.path_labels[0],
            end_label=c.path_labels[-1],
        )

        try:
            resp = await client.post(
                f"{backend_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"].get("content", "")

            # Parse JSON response
            text = raw.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

            data = json.loads(text)
            c.plausibility = float(data.get("score", 0))
            c.description = data.get("explanation", "")
            c.confidence = round(c.novelty_score * c.plausibility, 3)

            if c.plausibility >= threshold:
                scored.append(c)
                log.info(
                    f"  Hypothesis: [{c.path_labels[0]}] ... [{c.path_labels[-1]}] "
                    f"novelty={c.novelty_score:.2f} plausibility={c.plausibility:.2f} "
                    f"— {c.description}"
                )
        except Exception as e:
            log.warning(f"  Plausibility scoring failed: {e}")
            continue

    return scored


# ── Storage ─────────────────────────────────────────────────

async def store_hypotheses(
    pool: asyncpg.Pool,
    candidates: list[HypothesisCandidate],
) -> list[int]:
    """Insert hypotheses into symbol_hypotheses table. Returns IDs."""
    ids = []
    for c in candidates:
        row = await pool.fetchrow(
            """
            INSERT INTO symbol_hypotheses
                (description, path_nodes, path_edges, novelty_score, plausibility, confidence, status)
            VALUES ($1, $2::jsonb, $3::jsonb, $4, $5, $6, 'speculative')
            RETURNING id
            """,
            c.description or f"[{c.path_labels[0]}] may relate to [{c.path_labels[-1]}]",
            json.dumps(c.path_node_ids),
            json.dumps(c.path_edge_ids),
            c.novelty_score,
            c.plausibility,
            c.confidence,
        )
        ids.append(row["id"])
        log.info(f"  Stored hypothesis #{row['id']}: confidence={c.confidence:.2f}")
    return ids


async def update_hypothesis_status(
    pool: asyncpg.Pool,
    hypothesis_id: int,
    status: str,
    grounded_by: list[int] | None = None,
):
    """Transition hypothesis status: speculative → grounded | disputed | archived."""
    await pool.execute(
        """
        UPDATE symbol_hypotheses
        SET status = $2, grounded_by = $3::jsonb, evaluated_at = NOW()
        WHERE id = $1
        """,
        hypothesis_id,
        status,
        json.dumps(grounded_by) if grounded_by else None,
    )


async def hypothesis_stats(pool: asyncpg.Pool) -> dict:
    """Return hypothesis metrics."""
    rows = await pool.fetch(
        "SELECT status, COUNT(*) as cnt FROM symbol_hypotheses GROUP BY status"
    )
    by_status = {r["status"]: r["cnt"] for r in rows}
    total = sum(by_status.values())
    grounded = by_status.get("grounded", 0)
    return {
        "total": total,
        "by_status": by_status,
        "hit_rate": round(grounded / total, 3) if total > 0 else 0,
    }


# ── Public API: generate hypotheses from an activation ──────

async def generate_hypotheses(
    pool: asyncpg.Pool,
    activation_result,  # ActivationResult
    client: httpx.AsyncClient | None = None,
    backend_url: str | None = None,
    model: str | None = None,
    min_plausibility: float | None = None,
) -> list[HypothesisCandidate]:
    """Full pipeline: find novel paths → filter → score → store.

    Returns stored hypotheses. If no LLM client is provided, skips
    plausibility scoring and stores based on novelty alone.

    Args:
        min_plausibility: Override the global threshold for storing
            LLM-scored hypotheses. Pass 0.0 to keep all scored
            candidates (retains speculative hypotheses an LLM would
            discount but a human diagnostician might value).
    """
    t0 = time.monotonic()

    # Stage 1
    novel = await find_novel_paths(pool, activation_result.activated_nodes)
    stage1_count = len(novel)

    # Stage 2
    filtered = filter_trivial(novel)
    stage2_count = len(filtered)

    if not filtered:
        log.info(f"Hypothesis cascade: {stage1_count} paths → {stage2_count} after filter → 0 stored")
        return []

    # Stage 3 (if LLM available)
    if client and backend_url and model:
        scored = await score_plausibility(
            client, filtered, backend_url, model,
            min_plausibility=min_plausibility,
        )
    else:
        # No LLM: store based on novelty alone (for testing)
        scored = [c for c in filtered if c.novelty_score >= config.HYPOTHESIS_MIN_NOVELTY]
        for c in scored:
            c.confidence = c.novelty_score
            c.description = f"[{c.path_labels[0]}] may relate to [{c.path_labels[-1]}] via {' → '.join(c.path_edge_types)}"

    # Store
    if scored:
        await store_hypotheses(pool, scored)

    elapsed = time.monotonic() - t0
    log.info(
        f"Hypothesis cascade: {stage1_count} paths → {stage2_count} after filter "
        f"→ {len(scored)} stored ({elapsed:.1f}s)"
    )
    return scored
