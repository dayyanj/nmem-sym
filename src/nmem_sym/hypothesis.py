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

# 0.5.1: rewritten from path-validator to path-conditioned speculator.
# The pre-0.5.1 prompt asked "is there a plausible direct relationship
# between A and B?" given a path — the LLM rated graph structure rather
# than reaching beyond it. Output was uniformly topological narration of
# the form "X and Y are related because the graph says so". The rewritten
# prompt takes the path as evidence and asks the LLM to propose a
# *testable claim* about the direct relationship, plus a mechanism, plus
# what observation would distinguish it, plus a self-rated surprise level.
# See docs/0.5.1-implementation-plan.md item A.
PLAUSIBILITY_PROMPT = """\
You are reasoning about a knowledge graph in the domain of {domain}.
The system is exploring this question: {seed_query}

It has traversed this path through the graph as evidence:
{path_description}

Based on this path AND your knowledge of {domain}:

1. Propose a direct relationship between [{start_label}] and [{end_label}]
   that would be worth testing — not merely the indirect connection the
   graph already shows.
2. Articulate the mechanism — WHY might this direct relationship hold,
   referring to the evidence the path provides?
3. Identify what observation or experiment would confirm or refute it.
4. Rate how surprising the proposed claim would be to a domain expert:
     "low"      — already-known; the path just makes it explicit
     "moderate" — plausible but not obvious; worth running a test
     "high"     — would meaningfully extend what's known if confirmed
5. Rate plausibility 0.0–1.0 — how likely is this to be true given the
   evidence?

Respond with ONLY a JSON object (no other text):
{{
  "hypothesis": "<one-sentence statement of the proposed direct relationship>",
  "mechanism": "<one-sentence explanation grounded in the path>",
  "test": "<what observation would distinguish it>",
  "surprise_level": "low" | "moderate" | "high",
  "plausibility": <0.0-1.0>
}}"""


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
    # 0.5.1: context for storage. seed_query/seed_node_ids/domain are
    # carried in from the activation result so reviewers can judge
    # "surprising relative to what?"; mechanism/test/surprise_level are
    # populated by the LLM in score_plausibility.
    seed_query: str = ""
    seed_node_ids: list[int] = field(default_factory=list)
    domain: str | None = None
    mechanism: str = ""
    test_description: str = ""
    surprise_level: str = ""


# ── Stage 1: Find novel paths ──────────────────────────────


async def _compute_hub_node_ids(pool: asyncpg.Pool) -> set[int]:
    """Identify high-degree hub nodes to exclude as path intermediates.

    D2's smoking gun: a single `experiment` node held ~29% of all edges;
    every top hypothesis routed `X → exp_xxx → experiment → Y`,
    structurally valid but content-vacuous.

    Returns an empty set when the graph is below
    HYPOTHESIS_HUB_MIN_GRAPH_SIZE (every node looks like a hub on tiny
    graphs) or when HYPOTHESIS_HUB_DEGREE_PERCENTILE >= 100 (filter
    disabled).
    """
    if config.HYPOTHESIS_HUB_DEGREE_PERCENTILE >= 100:
        return set()
    try:
        node_count = await pool.fetchval(
            "SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived"
        ) or 0
    except Exception:
        return set()
    if node_count < config.HYPOTHESIS_HUB_MIN_GRAPH_SIZE:
        return set()

    # Compute the degree at the configured percentile cutoff. Anything
    # at or above that cutoff is treated as a hub.
    #
    # Bug history (codex 0.5.1 P1): the pre-fix query was
    #   SELECT COUNT(*) AS degree FROM symbol_edges GROUP BY id
    # where `id` is symbol_edges' PK — so every row had degree=1, the
    # percentile was 1, and the next query marked every connected node
    # as a hub. find_novel_paths then rejected almost every path because
    # every intermediate node had at least one edge. Now both queries
    # share the same UNION-ALL per-node-degree shape so the cutoff
    # matches the population it's filtering.
    cutoff_fraction = config.HYPOTHESIS_HUB_DEGREE_PERCENTILE / 100.0
    try:
        cutoff = await pool.fetchval(
            """
            SELECT percentile_cont($1) WITHIN GROUP (ORDER BY degree)
            FROM (
                SELECT node_id, SUM(c) AS degree FROM (
                    SELECT source_id AS node_id, COUNT(*) AS c
                        FROM symbol_edges GROUP BY source_id
                    UNION ALL
                    SELECT target_id AS node_id, COUNT(*) AS c
                        FROM symbol_edges GROUP BY target_id
                ) per_endpoint
                GROUP BY node_id
            ) node_degrees
            """,
            cutoff_fraction,
        )
    except Exception:
        return set()
    if not cutoff or cutoff <= 1:
        # Even after the percentile fix, a near-degenerate graph (mostly
        # leaf nodes) can produce a cutoff of 0 or 1 — treating those as
        # "hub" would reject every path. Bail out gracefully.
        return set()

    # Find the actual node IDs whose total degree >= cutoff. Same
    # UNION-ALL shape as the cutoff query so the population matches.
    try:
        rows = await pool.fetch(
            """
            SELECT node_id FROM (
                SELECT node_id, SUM(c) AS degree FROM (
                    SELECT source_id AS node_id, COUNT(*) AS c
                        FROM symbol_edges GROUP BY source_id
                    UNION ALL
                    SELECT target_id AS node_id, COUNT(*) AS c
                        FROM symbol_edges GROUP BY target_id
                ) per_endpoint
                GROUP BY node_id
            ) node_degrees
            WHERE degree >= $1
            """,
            cutoff,
        )
    except Exception:
        return set()
    return {row["node_id"] for row in rows}


def _path_quality(edge_types: list[str]) -> float:
    """Average edge-type weight across the path.

    Returns 0.0 for the empty list. Defaults to 0.5 (mid-weight) for any
    edge type not present in HYPOTHESIS_EDGE_TYPE_WEIGHTS so domain-
    extended edges don't get silently zero-weighted.
    """
    if not edge_types:
        return 0.0
    weights = [config.HYPOTHESIS_EDGE_TYPE_WEIGHTS.get(et, 0.5) for et in edge_types]
    return sum(weights) / len(weights)


def _all_associative(edge_types: list[str]) -> bool:
    """True if every edge in the path is from the ASSOCIATIVE category.

    Rejected at the path-extraction stage so they don't get LLM-scored.
    Paths composed entirely of `related_to` / `co_activates` produce
    topological narration — exactly the D4 failure mode.
    """
    if not edge_types:
        return False
    return all(et in config.ASSOCIATIVE_EDGE_TYPES for et in edge_types)


async def find_novel_paths(
    pool: asyncpg.Pool,
    activated_nodes: list,  # list[ActivatedNode]
) -> list[HypothesisCandidate]:
    """Extract multi-hop paths from activation where endpoints have no direct edge.

    Novelty score: f(hop_count, inverse ltp_scores, inverse traversal_counts).
    Paths through myelinated edges are LESS novel (well-established).

    0.5.1 changes:
      - Hop floor now reads config.HYPOTHESIS_MIN_HOPS (default 3) instead
        of the hardcoded < 2 it had used since 0.3.0.
      - Hub-degree filter excludes paths routed through degree-percentile
        hubs as intermediates (D2's experiment-node case).
      - Edge-type weighting penalises associative-heavy paths and rejects
        paths composed entirely of associative edges (D4's substrate
        complaint).
    """
    # Build paths from activated nodes (hop > 0 have paths)
    candidates = []
    nodes_by_id = {n.id: n for n in activated_nodes}

    # Snapshot of high-degree hub IDs for this generation pass. Single
    # query, reused for every path's intermediate check below.
    hub_node_ids = await _compute_hub_node_ids(pool)

    min_hops = config.HYPOTHESIS_MIN_HOPS

    for node in activated_nodes:
        # 0.5.1 Item C — the floor now reads config; bumping the constant
        # from 2 → 3 in config.py makes "trivial common-neighbour" paths
        # vanish from the candidate pool.
        if node.hop < min_hops or len(node.path) < (min_hops + 1):
            continue

        start_id = node.path[0]
        end_id = node.path[-1]
        if start_id == end_id:
            continue

        # 0.5.1 Item D — reject paths routed through a hub. Endpoints
        # are allowed to be hubs (we'd still want hypotheses about hub
        # nodes themselves); only intermediates are filtered.
        if hub_node_ids:
            intermediates = node.path[1:-1]
            if any(nid in hub_node_ids for nid in intermediates):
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

        # 0.5.1 Item E — reject paths composed entirely of associative
        # edges. These are structurally guaranteed to produce
        # topological narration ("X is related_to Y via Z, also
        # related_to"). With the 0.5.0 substrate fix in place, real
        # mechanism content is available; this filter is what stops
        # the hypothesis generator from defaulting to it.
        if _all_associative(edge_types):
            continue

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
    """Score novelty based on edge LTP, traversal counts, and edge-type
    quality.

    Higher novelty = lower LTP (less established) + lower traversal count
    (less explored) + higher edge-type weight (causal-heavy path).

    0.5.1 Item E: added path quality (average edge-type weight) as a
    component. Pre-0.5.1 a path through all `related_to` could match a
    path through all `causes` if their LTP and traversal counts were
    comparable, even though the causal path is structurally more
    informative.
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

    # Novelty: inverse of establishment + path quality
    ltp_novelty = 1.0 - avg_ltp
    traversal_novelty = 1.0 / (1.0 + avg_traversals * 0.1)
    myelination_penalty = 0.5 if any_myelinated else 1.0
    path_quality = _path_quality(candidate.path_edge_types)

    candidate.novelty_score = round(
        ltp_novelty * 0.3
        + traversal_novelty * 0.3
        + (candidate.hop_count / 5.0) * 0.15
        + path_quality * 0.25,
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
    *,
    domain: str | None = None,
    seed_query: str = "",
) -> list[HypothesisCandidate]:
    """LLM scores plausibility of surviving candidates.

    Only candidates above min_plausibility are returned. Candidates are
    ranked by novelty_score descending before the MAX_PER_ACTIVATION
    budget is applied, so the most novel paths are preferred over
    arbitrary ordering from the search.

    0.5.1 changes:
      - Accepts `domain` and `seed_query` and threads them into the
        rewritten PLAUSIBILITY_PROMPT so the LLM has context about what
        the system was asked to explore.
      - Parses the new prompt's structured output (hypothesis,
        mechanism, test, surprise_level, plausibility) and populates the
        candidate's new fields. The legacy `description` field is
        synthesized from `hypothesis` + `mechanism` for backwards
        compatibility with existing readers.
    """
    # Use `is not None` — `0.0 or X` would short-circuit to X (0.0 is falsy)
    threshold = (
        min_plausibility if min_plausibility is not None
        else config.HYPOTHESIS_MIN_PLAUSIBILITY
    )
    scored = []

    # Pick the top-N most novel candidates for LLM scoring.
    ranked = sorted(candidates, key=lambda c: c.novelty_score, reverse=True)
    domain_str = domain or "general"
    seed_str = seed_query or "(no seed query)"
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
            domain=domain_str,
            seed_query=seed_str,
        )

        try:
            resp = await client.post(
                f"{backend_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 512,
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
            # New prompt: 'plausibility' field. Tolerate the legacy
            # 'score' name so partial rollouts don't blow up.
            c.plausibility = float(data.get("plausibility", data.get("score", 0)))
            c.mechanism = (data.get("mechanism") or "").strip()
            c.test_description = (data.get("test") or "").strip()
            surprise = (data.get("surprise_level") or "").strip().lower()
            if surprise not in ("low", "moderate", "high"):
                surprise = ""
            c.surprise_level = surprise
            hypothesis = (data.get("hypothesis") or data.get("explanation") or "").strip()
            # Synthesize the legacy description field from the new fields
            # so existing readers (search augmentation, viz, etc.) keep
            # working without schema awareness.
            if hypothesis and c.mechanism:
                c.description = f"{hypothesis} — {c.mechanism}"
            else:
                c.description = hypothesis or c.mechanism
            c.confidence = round(c.novelty_score * c.plausibility, 3)
            # Carry the activation context through onto each scored
            # candidate so store_hypotheses persists it.
            c.seed_query = seed_str
            c.domain = domain

            if c.plausibility >= threshold:
                scored.append(c)
                log.info(
                    f"  Hypothesis: [{c.path_labels[0]}] ... [{c.path_labels[-1]}] "
                    f"novelty={c.novelty_score:.2f} plausibility={c.plausibility:.2f} "
                    f"surprise={c.surprise_level or '-'} — {c.description}"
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
    """Insert hypotheses into symbol_hypotheses table. Returns IDs.

    0.5.1: persists seed_query, seed_node_ids, domain_context, mechanism,
    test_description, surprise_level (migration 008). Existing columns
    keep their pre-0.5.1 shape so legacy readers continue to work; the
    new fields fall back to NULL when not populated.
    """
    ids = []
    for c in candidates:
        row = await pool.fetchrow(
            """
            INSERT INTO symbol_hypotheses
                (description, path_nodes, path_edges,
                 novelty_score, plausibility, confidence, status,
                 seed_query, seed_node_ids, domain_context,
                 mechanism, test_description, surprise_level)
            VALUES ($1, $2::jsonb, $3::jsonb,
                    $4, $5, $6, 'speculative',
                    $7, $8::jsonb, $9,
                    $10, $11, $12)
            RETURNING id
            """,
            c.description or f"[{c.path_labels[0]}] may relate to [{c.path_labels[-1]}]",
            json.dumps(c.path_node_ids),
            json.dumps(c.path_edge_ids),
            c.novelty_score,
            c.plausibility,
            c.confidence,
            c.seed_query or None,
            json.dumps(c.seed_node_ids) if c.seed_node_ids else None,
            c.domain,
            c.mechanism or None,
            c.test_description or None,
            c.surprise_level or None,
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


# ── 0.5.4: Auto-grounding ────────────────────────────────────


@dataclass
class HypothesisGroundingStats:
    """Outcomes from one auto-grounding pass."""
    checked: int = 0
    confirmed: int = 0
    skipped_no_evidence: int = 0
    ltp_edges_applied: int = 0


async def auto_ground_hypotheses(
    pool,
    embedder,
    *,
    similarity: float | None = None,
    min_age_hours: int | None = None,
    ttl_hours: int | None = None,
) -> HypothesisGroundingStats:
    """Scan pending hypotheses for LTM evidence and confirm matches.

    Mirrors PredictionPlugin._dreamstate_ground (prediction.py:1236):

      1. Fetch hypotheses with status='speculative' older than min_age_hours
         (gives external observation a chance to land first).
      2. For each, embed the hypothesis description.
      3. Search nmem_long_term_memory for entries created after the
         hypothesis was created with cosine similarity ≥ threshold.
      4. If matches found → confirm (LTP on path edges, status='grounded',
         grounded_by records the LTM ids).
      5. If no matches AND hypothesis age > ttl_hours → leave speculative.
         We don't auto-refute on absence — too aggressive. The existing
         30-day TTL archival handles cleanup.

    Returns HypothesisGroundingStats. The caller (dreamstate cycle)
    decides what to do with them.

    Defensive — failures inside the loop log warnings and continue so
    one bad row doesn't take down a whole grounding pass.
    """
    sim = (similarity if similarity is not None
           else config.HYPOTHESIS_GROUNDING_SIMILARITY)
    min_age = (min_age_hours if min_age_hours is not None
               else config.HYPOTHESIS_GROUNDING_MIN_AGE_HOURS)
    ttl = (ttl_hours if ttl_hours is not None
           else config.HYPOTHESIS_GROUNDING_TTL_HOURS)
    stats = HypothesisGroundingStats()

    try:
        pending = await pool.fetch(
            """
            SELECT id, description, path_edges, created_at
            FROM symbol_hypotheses
            WHERE status = 'speculative'
              AND created_at < NOW() - make_interval(hours => $1)
              AND created_at > NOW() - make_interval(hours => $2)
            ORDER BY created_at ASC
            LIMIT 100
            """,
            min_age, ttl,
        )
    except Exception as e:
        log.warning("auto_ground_hypotheses: fetch pending failed: %s", e)
        return stats

    if not pending:
        return stats

    for row in pending:
        stats.checked += 1
        try:
            description = row["description"] or ""
            if not description:
                continue
            outcome_emb = embedder.encode(description).tolist()

            # Search LTM for matching evidence created AFTER the
            # hypothesis (we're looking for confirmation, not pre-existing
            # statements that would have been part of the original
            # extraction).
            #
            # 0.5.4 codex P2: skip rows explicitly marked
            # `metadata.supports = false` (refuting evidence written via
            # observe_hypothesis_evidence(supports=False)). Embedding
            # similarity does not capture negation — "X reduces Y" and
            # "X does NOT reduce Y" embed similarly — so without this
            # filter the auto-grounder would confirm hypotheses on
            # refuting observations. The metadata containment check is
            # a single JSONB op and is index-friendly.
            confirming = await pool.fetch(
                f"""
                SELECT id, content,
                       1 - (embedding <=> $1::vector) AS similarity
                FROM nmem_long_term_memory
                WHERE created_at > $2
                  AND embedding IS NOT NULL
                  AND 1 - (embedding <=> $1::vector) > {sim}
                  AND NOT (
                      metadata IS NOT NULL
                      AND metadata @> '{{"supports": false}}'::jsonb
                  )
                ORDER BY similarity DESC
                LIMIT 3
                """,
                json.dumps(outcome_emb),
                row["created_at"],
            )

            if not confirming:
                stats.skipped_no_evidence += 1
                continue

            entry_ids = [r["id"] for r in confirming]
            await update_hypothesis_status(
                pool, row["id"], "grounded", grounded_by=entry_ids,
            )
            stats.confirmed += 1

            # Apply LTP to the hypothesis's path edges so the cognitive
            # layer reinforces the traversal pattern that produced the
            # confirmed hypothesis. Mirrors the prediction grounding.
            raw_edges = row["path_edges"]
            path_edges = (
                raw_edges if isinstance(raw_edges, list)
                else json.loads(raw_edges) if raw_edges
                else []
            )
            if path_edges:
                from nmem_sym.plasticity import apply_ltp
                await apply_ltp(pool, path_edges)
                stats.ltp_edges_applied += len(path_edges)

            log.info(
                "Hypothesis #%d auto-grounded via LTM %s (sim≥%.2f)",
                row["id"], entry_ids, sim,
            )
        except Exception as e:
            log.warning("auto_ground_hypotheses: row %s failed: %s", row.get("id"), e)
            continue

    if stats.checked:
        log.info(
            "Hypothesis auto-grounding: %d checked, %d confirmed, %d no-evidence",
            stats.checked, stats.confirmed, stats.skipped_no_evidence,
        )
    return stats


async def hypothesis_stats(pool: asyncpg.Pool) -> dict:
    """Return hypothesis metrics.

    0.5.5: hit_rate is now computed over *gradable* hypotheses only —
    those with `surprise_level != 'low'`. Hole-bridge hypotheses are
    tagged 'low' (see dreamstate._hypothesize_holes) because they're
    structural pointers, not testable claims; including them in
    hit_rate dragged the figure toward zero on any deployment with
    dreamstate running, which gave the appraiser a misleading signal.
    """
    rows = await pool.fetch(
        "SELECT status, COUNT(*) as cnt FROM symbol_hypotheses GROUP BY status"
    )
    by_status = {r["status"]: r["cnt"] for r in rows}
    total = sum(by_status.values())

    # Gradable subset: anything that isn't tagged surprise_level='low'.
    # NULL surprise_level (legacy pre-0.5.1 hypotheses) is included as
    # gradable — we don't know what they are, so don't exclude them.
    try:
        gradable_row = await pool.fetchrow(
            """
            SELECT
                COUNT(*) FILTER (WHERE surprise_level IS DISTINCT FROM 'low') AS gradable,
                COUNT(*) FILTER (WHERE surprise_level IS DISTINCT FROM 'low'
                                 AND status = 'grounded')                     AS grounded
            FROM symbol_hypotheses
            """
        )
        gradable = (gradable_row["gradable"] or 0) if gradable_row else 0
        grounded_gradable = (gradable_row["grounded"] or 0) if gradable_row else 0
        hit_rate = round(grounded_gradable / gradable, 3) if gradable else 0
    except Exception:
        # Older databases without the surprise_level column — fall back
        # to the legacy whole-population hit_rate.
        grounded_gradable = by_status.get("grounded", 0)
        gradable = total
        hit_rate = round(grounded_gradable / total, 3) if total > 0 else 0

    return {
        "total": total,
        "by_status": by_status,
        "gradable": gradable,
        "grounded_gradable": grounded_gradable,
        "hit_rate": hit_rate,
    }


# ── Public API: generate hypotheses from an activation ──────

async def generate_hypotheses(
    pool: asyncpg.Pool,
    activation_result,  # ActivationResult
    client: httpx.AsyncClient | None = None,
    backend_url: str | None = None,
    model: str | None = None,
    min_plausibility: float | None = None,
    *,
    domain: str | None = None,
    min_surprise: str | None = None,
) -> list[HypothesisCandidate]:
    """Full pipeline: find novel paths → filter → score → store.

    Returns stored hypotheses. If no LLM client is provided, skips
    plausibility scoring and stores based on novelty alone.

    Args:
        min_plausibility: Override the global threshold for storing
            LLM-scored hypotheses. Pass 0.0 to keep all scored
            candidates.
        domain: Optional domain hint (e.g. "physics", "pharmacology")
            threaded into the LLM prompt so the surprise rating and
            mechanism are calibrated to the field. Pulled from
            SymbolGraph.domain by upstream callers.
        min_surprise: If set, drop scored candidates whose surprise_level
            is below the threshold. Accepts "low" (no filter), "moderate"
            (drop low), or "high" (drop low + moderate). Used by
            dreamstate's Item G filter — see docs/0.5.1-implementation-plan.md.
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

    # Seed metadata for this activation, carried onto every stored
    # candidate so reviewers can judge "surprising relative to what?"
    seed_query = getattr(activation_result, "query", "") or ""
    seed_node_ids = [
        s.id for s in getattr(activation_result, "seed_nodes", []) if hasattr(s, "id")
    ]
    for c in filtered:
        c.seed_query = seed_query
        c.seed_node_ids = seed_node_ids
        c.domain = domain

    # Stage 3 (if LLM available)
    if client and backend_url and model:
        scored = await score_plausibility(
            client, filtered, backend_url, model,
            min_plausibility=min_plausibility,
            domain=domain,
            seed_query=seed_query,
        )
    else:
        # No LLM: store based on novelty alone (for testing). Keep the
        # legacy templated description so callers without an LLM still
        # get readable output, but persist the new context fields too.
        scored = [c for c in filtered if c.novelty_score >= config.HYPOTHESIS_MIN_NOVELTY]
        for c in scored:
            c.confidence = c.novelty_score
            c.description = (
                f"[{c.path_labels[0]}] may relate to [{c.path_labels[-1]}] "
                f"via {' → '.join(c.path_edge_types)}"
            )

    # Optional Item G filter: drop candidates below the requested
    # surprise level. Applied AFTER scoring so the LLM has a chance
    # to rate each path; the prompt asks for surprise_level explicitly
    # so this filter rejects "I traced an obvious path" outputs.
    if min_surprise:
        allowed = {"low": {"low", "moderate", "high"},
                   "moderate": {"moderate", "high"},
                   "high": {"high"}}.get(min_surprise.lower())
        if allowed is not None:
            kept = []
            for c in scored:
                # Empty surprise_level (e.g. LLM-skipped path or non-LLM
                # mode) survives the filter — Item G is about LLM
                # opinions, not silent rejections.
                if not c.surprise_level or c.surprise_level in allowed:
                    kept.append(c)
            dropped = len(scored) - len(kept)
            if dropped:
                log.info(
                    "  surprise_level filter (min=%s) dropped %d/%d candidates",
                    min_surprise, dropped, len(scored),
                )
            scored = kept

    # Store
    if scored:
        await store_hypotheses(pool, scored)

    elapsed = time.monotonic() - t0
    log.info(
        f"Hypothesis cascade: {stage1_count} paths → {stage2_count} after filter "
        f"→ {len(scored)} stored ({elapsed:.1f}s)"
    )
    return scored
