"""
Hypothesis Generator — Creative Inference via Graph Path Analysis

Three-stage cascade:
1. Find novel paths: multi-hop paths where endpoints lack a direct edge
2. Filter trivial: remove short, obvious, or redundant candidates
3. Score plausibility: LLM evaluates surviving candidates (expensive, only for survivors)

Most activations produce zero hypotheses. The cascade ensures LLM cost
is incurred only for genuinely novel multi-hop connections.
"""
import asyncio
import itertools
import json
import logging
import math
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field

import asyncpg
import httpx

from nmem_sym import config
from nmem_sym.viz_events import viz_emit, viz_llm, viz_record_usage, REGION_PARIETAL

log = logging.getLogger(__name__)


def _naive(dt):
    """Strip tzinfo from an aware datetime so it compares against nmem's naive
    TIMESTAMP columns (nmem_long_term_memory.created_at). asyncpg rejects a
    naive-vs-aware comparison, and symbol_* tables are TIMESTAMPTZ (aware) while
    nmem's LTM is TIMESTAMP (naive) — see nmem's 0.9.2 fix for the same class.
    Leaves naive datetimes, strings (test mocks), and None untouched."""
    return dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) is not None else dt

# 0.5.1: rewritten from path-validator to path-conditioned speculator.
# The pre-0.5.1 prompt asked "is there a plausible direct relationship
# between A and B?" given a path — the LLM rated graph structure rather
# than reaching beyond it. Output was uniformly topological narration of
# the form "X and Y are related because the graph says so". The rewritten
# prompt takes the path as evidence and asks the LLM to propose a
# *testable claim* about the direct relationship, plus a mechanism, plus
# what observation would distinguish it, plus a self-rated surprise level.
# See .dev-notes/0.5.1-implementation-plan.md item A.
#
# 0.6.0 Stage B: added a structured `test_predicate` field. The pre-0.6.0
# prompt asked for a `test` natural-language description that nothing
# read — the auto-grounder did fuzzy similarity against the hypothesis
# description, not against the test predicate. Now the LLM also emits a
# JSON predicate the watcher actually checks: kind ('ltm_observation' |
# 'edge_appearance' | 'prediction_outcome'), anchors, watch_for,
# polarity, ltm_query_hint. The natural-language `test` stays as the
# human-readable fallback when JSON parse fails. See
# .dev-notes/0.6.0-implementation-plan.md Stage B.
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
6. Provide a STRUCTURED test predicate the system will use to confirm
   or refute the hypothesis later. This is what closes the inference
   loop — it's not narrative, it's a machine-checkable specification.

   For "kind", pick one of:
     "ltm_observation"     — expect to see a future memory entry
                             discussing the predicted relationship
     "edge_appearance"     — expect a new edge of a specific type to
                             appear in the graph between the anchors
     "prediction_outcome"  — defer to the prediction plugin's grounding

   "anchors" is the array of concept labels the predicate is about —
   typically [{start_label}, {end_label}].

   "watch_for" is a short phrase (under 20 words) describing the
   specific observation that would confirm the hypothesis. This phrase
   gets embedded and searched against future LTM rows. Be concrete:
   "X increases Y by N%" beats "X affects Y".

   "polarity" is "confirms" or "refutes" — what role does watch_for
   play. Usually "confirms" but for hypotheses framed as negations
   (e.g. "X does NOT cause Y"), "refutes" is correct.

   "refute_when" is REQUIRED and is the whole point of the test: the
   concrete observation that would show the hypothesis is WRONG. It is
   a different observation from watch_for, not its negation — "X does
   not cause Y" is not observable, but "Y occurs with no X beforehand"
   is. If you cannot state one, the hypothesis is not worth recording;
   say so in "test" and keep refute_when empty rather than inventing a
   condition that cannot be seen.

   "temporal_scope" says how long the claim is asserted to hold, because
   what is true now may not be later:
     "persistent" — expected to keep holding. A later contradiction
                    means the world CHANGED, not that you were wrong.
     "windowed"   — expected to hold for a bounded period.
     "point"      — one occurrence is enough; it cannot lapse.

   "horizon_days" is how long to watch before silence counts against
   the hypothesis. Short for things that should show up quickly, long
   for slow relationships. Without it a hypothesis never fails, it is
   just never revisited.

   "ltm_query_hint" is the embedding-search query — terser than
   watch_for, optimized for similarity match.

   "expected_edge_type" is OPTIONAL — only set it when
   kind="edge_appearance". It MUST be one of the edge types this graph
   actually uses, listed here:

   {edge_vocabulary}

   Inventing a type outside that list makes the test unresolvable: the
   watcher looks for an edge that can never appear, so the hypothesis
   can neither be confirmed nor refuted. 59% of previously generated
   predicates failed this way. If none of the listed types fits, omit
   the field and the watcher will check any causal-class edge between
   the anchors.

Respond with ONLY a JSON object (no other text):
{{
  "hypothesis": "<one-sentence statement of the proposed direct relationship>",
  "mechanism": "<one-sentence explanation grounded in the path>",
  "test": "<what observation would distinguish it>",
  "surprise_level": "low" | "moderate" | "high",
  "plausibility": <0.0-1.0>,
  "test_predicate": {{
    "kind": "ltm_observation" | "edge_appearance" | "prediction_outcome",
    "anchors": ["<concept>", "<concept>"],
    "watch_for": "<concrete expected observation>",
    "refute_when": "<concrete observation that would show this is WRONG>",
    "polarity": "confirms" | "refutes",
    "ltm_query_hint": "<short phrase for similarity search>",
    "refute_query_hint": "<short phrase for the refuting observation>",
    "temporal_scope": "persistent" | "windowed" | "point",
    "horizon_days": <number>
  }}
}}"""


# 0.6.0 Stage C — Abductive generator prompt.
#
# Humans hypothesise most when something surprises them. The path_bridge
# generator runs autonomously on a periodic schedule from underexplored
# graph regions; the abductive generator runs reactively from a specific
# surprise event (a failed prediction, a refuted hypothesis, a triple
# that contradicts the graph). The seed is a single observation, not an
# endpoint pair; the LLM is asked to propose CAUSES, not to validate a
# path.
#
# Structure:
#   - {observation_description}: the surprising thing
#   - {observation_kind}: prediction_failed | hypothesis_disputed |
#                         extraction_contradiction
#   - {graph_evidence}: candidate causes drawn from causal-filtered
#                       activation, formatted as a numbered list
#                       (one per candidate, with each candidate's
#                       relevant outgoing causal edges)
#   - {domain}, {max_hypotheses}: same role as in PLAUSIBILITY_PROMPT
ABDUCTIVE_PROMPT = """\
You are reasoning about a knowledge graph in the domain of {domain}.

The system observed something that surprised it. The observation:

  {observation_description}
  ({observation_kind})

The system activated its causal graph from this observation and
identified the following candidate concepts that have outgoing causal
edges and could plausibly have produced the observation:

{graph_evidence}

Your task is abductive inference — given the observation and the graph
evidence, propose the {max_hypotheses} most likely causes. Each cause
must be:
  - A specific concept from the candidate list (not a free-form
    invention; the graph is what the system can act on)
  - Accompanied by a mechanism explaining HOW it would produce the
    observation
  - Accompanied by a test predicate the system can use to confirm
    or refute the cause via future observations
  - Rated for plausibility (0.0–1.0) and surprise level

Respond with ONLY a JSON object (no other text):
{{
  "candidates": [
    {{
      "hypothesis": "<one-sentence statement of the candidate cause>",
      "anchor_concept": "<the exact label of the candidate from the list above>",
      "mechanism": "<how this cause would produce the observed effect>",
      "test": "<what observation would confirm or refute this cause>",
      "surprise_level": "low" | "moderate" | "high",
      "plausibility": <0.0-1.0>,
      "test_predicate": {{
        "kind": "ltm_observation" | "edge_appearance" | "prediction_outcome",
        "anchors": ["<cause_concept>", "<observation_concept>"],
        "watch_for": "<concrete observation that would confirm>",
        "polarity": "confirms" | "refutes",
        "ltm_query_hint": "<short phrase for similarity search>"
      }}
    }}
  ]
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
    # 0.6.0 Stage B: structured form of the test field. The watcher reads
    # `test_predicate.watch_for` for the embedding query and dispatches
    # by `kind` when checking confirming/refuting evidence. Empty dict
    # when the LLM call fails or the parse misses; auto-grounder falls
    # back to the legacy description-similarity path in that case.
    test_predicate: dict = field(default_factory=dict)
    # 0.6.0 Stage C: populated by abductive shape generators with the
    # upstream surprise event id (failed prediction, disputed
    # hypothesis, contradiction). Empty for path_bridge and other
    # autonomous shapes. Stored as JSONB on symbol_hypotheses.
    surprise_source: dict = field(default_factory=dict)
    # 0.6.0 Stage A: hypothesis type — drives the per-shape generator
    # used and the per-shape filter defaults. Default 'path_bridge'
    # matches the only shape that existed before 0.6.0.
    hypothesis_type: str = "path_bridge"


# ── 0.6.0 Stage B: structured test predicate normalisation ──

_VALID_PREDICATE_KINDS = {"ltm_observation", "edge_appearance", "prediction_outcome"}
_VALID_POLARITIES = {"confirms", "refutes"}

# How long a claim is asserted to hold. Truth here is time-bounded — a
# relationship that holds today may not next month — so a test that does not say
# WHEN it should hold cannot be evaluated, only accumulated.
#
#   persistent — expected to keep holding; a later contradiction is a LAPSE
#                (the world moved), not an error
#   windowed   — expected to hold for a bounded period; silence past the horizon
#                refutes it
#   point      — a single occurrence is enough; it never lapses
_VALID_TEMPORAL_SCOPES = {"persistent", "windowed", "point"}

# Default watch period before absence of evidence counts against a falsifiable
# hypothesis. Conservative: long enough that a quiet week does not refute a real
# claim, short enough that hypotheses stop living forever (95.2% of them sit in
# `speculative` having never been revisited).
_DEFAULT_HORIZON_DAYS = 14


def _normalise_test_predicate(
    raw: dict,
    *,
    fallback_anchors: list[str],
    fallback_watch_for: str,
) -> dict:
    """Normalise the LLM-emitted test_predicate into a stable shape.

    The watcher trusts the returned dict's shape — any missing or
    malformed field becomes a defaulted-or-fallback value rather than
    being passed through unchanged. This keeps the closed-loop machinery
    robust against partial LLM compliance without hiding the parse
    failure entirely: callers can inspect predicate.get('kind') to know
    whether structured or fallback path will be used.

    Defaults:
      kind          → 'ltm_observation' if missing or unrecognised
      anchors       → from path endpoints if missing
      watch_for     → from the description test if missing
      polarity      → 'confirms' if missing or unrecognised
      ltm_query_hint → watch_for if missing (auto-grounder will
                      use one or the other)

    Returns an empty dict ({}) only when *no* salvage is possible —
    i.e. the raw input wasn't a dict at all. Empty-dict signals the
    auto-grounder to skip structured matching and use the legacy
    description-fuzzy fallback (same behaviour as pre-0.6.0).
    """
    if not isinstance(raw, dict):
        return {}

    kind = str(raw.get("kind") or "").strip().lower()
    if kind not in _VALID_PREDICATE_KINDS:
        kind = "ltm_observation"

    anchors_raw = raw.get("anchors")
    if isinstance(anchors_raw, list) and anchors_raw:
        anchors = [str(a).strip() for a in anchors_raw if str(a).strip()]
    else:
        anchors = [str(a).strip() for a in fallback_anchors if str(a).strip()]

    watch_for = str(raw.get("watch_for") or "").strip()
    if not watch_for:
        watch_for = fallback_watch_for or " ".join(anchors)

    polarity = str(raw.get("polarity") or "").strip().lower()
    if polarity not in _VALID_POLARITIES:
        polarity = "confirms"

    # ── Falsifiability: the observation that would make this WRONG ──
    #
    # The old contract carried one `watch_for` plus a polarity LABEL, and the
    # prompt said "usually confirms" — so 99.3% of 482 live hypotheses were
    # emitted as `confirms` and the test could only ever succeed. A test with no
    # failing observation is not a test.
    #
    # `refute_when` is a SEPARATE observation, not the negation of `watch_for`:
    # "X does not cause Y" is not observable, whereas "Y occurs without X" is.
    refute_when = str(raw.get("refute_when") or "").strip()
    refute_query_hint = str(raw.get("refute_query_hint") or "").strip() or refute_when

    temporal_scope = str(raw.get("temporal_scope") or "").strip().lower()
    if temporal_scope not in _VALID_TEMPORAL_SCOPES:
        temporal_scope = "persistent"

    try:
        horizon_days = float(raw.get("horizon_days") or 0) or _DEFAULT_HORIZON_DAYS
    except (TypeError, ValueError):
        horizon_days = _DEFAULT_HORIZON_DAYS
    horizon_days = max(1.0, min(horizon_days, 365.0))

    ltm_query_hint = str(raw.get("ltm_query_hint") or "").strip()
    if not ltm_query_hint:
        ltm_query_hint = watch_for

    # Codex P2 (0.6.0 final): preserve expected_edge_type when the LLM
    # provides one — used by edge_appearance kind to filter against
    # the predicted edge type rather than ANY edge between the anchors.
    expected_edge_type = str(raw.get("expected_edge_type") or "").strip().lower()

    out = {
        "kind": kind,
        "anchors": anchors,
        "watch_for": watch_for,
        "polarity": polarity,
        "ltm_query_hint": ltm_query_hint,
        "temporal_scope": temporal_scope,
        "horizon_days": horizon_days,
        # Recorded explicitly so the watcher never has to INFER whether silence
        # is meaningful, and so the share of falsifiable hypotheses is a
        # queryable number rather than something to be re-derived.
        "falsifiable": bool(refute_when),
    }
    if refute_when:
        out["refute_when"] = refute_when
        out["refute_query_hint"] = refute_query_hint
    if expected_edge_type:
        out["expected_edge_type"] = expected_edge_type
    return out


def predicate_horizon(predicate: dict, created_at):
    """When this test should have produced an observation.

    Past this with no confirming evidence, silence refutes a FALSIFIABLE
    hypothesis. It must never refute an unfalsifiable one: if the generator gave
    us no failing observation, absence tells us nothing about the claim, only
    about the test — and punishing the hypothesis for the test's weakness would
    manufacture an error signal rather than discover one.
    """
    from datetime import timedelta
    if not isinstance(predicate, dict) or not predicate.get("falsifiable"):
        return None
    if predicate.get("temporal_scope") == "point":
        # A single occurrence suffices and may come at any time; silence here is
        # genuinely uninformative.
        return None
    try:
        days = float(predicate.get("horizon_days") or _DEFAULT_HORIZON_DAYS)
    except (TypeError, ValueError):
        days = _DEFAULT_HORIZON_DAYS
    return created_at + timedelta(days=days)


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
    if config.settings.hypothesis_hub_degree_percentile >= 100:
        return set()
    try:
        node_count = await pool.fetchval(
            "SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived"
        ) or 0
    except Exception:
        return set()
    if node_count < config.settings.hypothesis_hub_min_graph_size:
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
    cutoff_fraction = config.settings.hypothesis_hub_degree_percentile / 100.0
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
      - Hop floor now reads config.settings.hypothesis_min_hops (default 3) instead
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

    min_hops = config.settings.hypothesis_min_hops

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

        # T013: build the edge sequence from ADJACENT path pairs only. The
        # prior code collected EVERY incoming edge of any path node, so an edge
        # arriving from an OFF-path node (a convergence onto a path node) was
        # credited to this path — the edge sequence no longer matched the node
        # sequence, and confirm/refute plasticity then reinforced/weakened
        # unrelated edges. For each step prev→cur, take only cur's incoming
        # edges whose source IS the path predecessor.
        for prev, cur in zip(node.path, node.path[1:]):
            cur_node = nodes_by_id.get(cur)
            if not cur_node or not cur_node.edges_in:
                continue
            for e in cur_node.edges_in:
                if (e.get("source_id") == prev and e.get("edge_id")
                        and e["edge_id"] not in edge_ids):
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

async def self_node_evidence(pool, node_ids: list[int]) -> dict:
    """`{node_id: because}` for self-model nodes carrying synthesized causal factors.

    The self-model used to inline those factors into the node LABEL
    ("I struggle with concept predictions BECAUSE: avg LTP 0.13 ..."), which is
    what made this agent's introspective hypotheses MECHANISTIC rather than vague
    — 31.7% of its output, and the channel that produced the most useful insight
    in this remediation. That inlining also broke the assessment's upsert key and
    orphaned a node per cycle, so the factors now live in `metadata`.

    Moving them there without reading them back HERE would have quietly cost the
    capability: hypothesis prompts are built from path labels alone, so the seed
    text would have thinned to "I struggle with concept predictions" with no
    mechanism attached. Returns {} on any failure — enrichment is additive.
    """
    if not node_ids:
        return {}
    try:
        rows = await pool.fetch(
            """
            SELECT id,
                   -- `because` is the synthesized causal clause on assessments
                   -- and trends. `evidence` is the observation's own numbers
                   -- (counts, accuracies, rates) — written by record_observations
                   -- when they were taken OUT of the label, and read by nothing
                   -- until now. Without this, stabilising observation labels
                   -- removed those numbers from the seed text with no read-back:
                   -- the same write-only regression, one node type over.
                   -- `because` only: assessments and trends synthesize one, and
                   -- record_observations now writes a prose summary beside its
                   -- raw `evidence`. Falling back to the evidence blob itself
                   -- rendered `{"total": 15, "domain": "concept"}` verbatim into
                   -- the plausibility prompt, in jsonb key order.
                   metadata->>'because' AS because
            FROM symbol_nodes
            WHERE id = ANY($1::bigint[])
              AND node_type LIKE 'self%'
              AND metadata ? 'because'
            """,
            [int(i) for i in node_ids],
        )
        return {r["id"]: r["because"] for r in rows if r["because"]}
    except Exception as e:  # noqa: BLE001 — additive; never break generation
        log.debug("self_node_evidence failed: %s", e)
        return {}


async def score_plausibility(
    client: httpx.AsyncClient,
    candidates: list[HypothesisCandidate],
    backend_url: str,
    model: str,
    min_plausibility: float | None = None,
    *,
    domain: str | None = None,
    seed_query: str = "",
    pool_for_evidence=None,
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
    # Causal factors for any self-model nodes on these paths, so an introspective
    # seed still carries its mechanism (see self_node_evidence). One query for the
    # whole batch; {} when there are none, which is the common case.
    _self_evidence = await self_node_evidence(
        pool_for_evidence,
        [nid for c in ranked[:config.HYPOTHESIS_MAX_PER_ACTIVATION]
         for nid in (c.path_node_ids or [])],
    ) if pool_for_evidence is not None else {}

    # The live edge vocabulary, supplied to the generator rather than only
    # measured after the fact. `live_edge_vocabulary` already existed — Phase 0
    # added it to COUNT unresolvable predicates — but nothing fed it back into
    # generation, so the model kept inventing types (59.1% of edge_appearance
    # predicates named something the graph does not have, making those tests
    # unresolvable in both directions).
    edge_vocab_str = "(unavailable — omit expected_edge_type)"
    if pool_for_evidence is not None:
        try:
            vocab = await live_edge_vocabulary(pool_for_evidence)
            if vocab:
                edge_vocab_str = ", ".join(sorted(vocab))
        except Exception as e:  # noqa: BLE001 — generation must not depend on it
            log.debug("edge vocabulary unavailable for generation: %s", e)

    for c in ranked[:config.HYPOTHESIS_MAX_PER_ACTIVATION]:
        # Build path description
        parts = []
        for i, label in enumerate(c.path_labels):
            nid = (c.path_node_ids[i]
                   if c.path_node_ids and i < len(c.path_node_ids) else None)
            because = _self_evidence.get(nid)
            parts.append(f"[{label} — {because}]" if because else f"[{label}]")
            if i < len(c.path_edge_types):
                parts.append(f" --{c.path_edge_types[i]}--> ")
        path_desc = "".join(parts)

        prompt = PLAUSIBILITY_PROMPT.format(
            path_description=path_desc,
            start_label=c.path_labels[0],
            end_label=c.path_labels[-1],
            domain=domain_str,
            seed_query=seed_str,
            edge_vocabulary=edge_vocab_str,
        )

        try:
            async with viz_llm("hypothesis", REGION_PARIETAL, model=model):
                resp = await client.post(
                    f"{backend_url}/chat/completions",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                        "max_tokens": config.settings.hypothesis_plausibility_max_tokens,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=model)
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
            # 0.6.0 Stage B: parse the structured test_predicate. The
            # field is validated for shape but not semantics — a
            # malformed kind or polarity downgrades gracefully (the
            # watcher's fallback path is the legacy description-fuzzy
            # match, so a missing predicate doesn't break the loop, it
            # just makes evidence accumulation noisier).
            raw_predicate = data.get("test_predicate") or {}
            c.test_predicate = _normalise_test_predicate(
                raw_predicate,
                fallback_anchors=[c.path_labels[0], c.path_labels[-1]],
                fallback_watch_for=(data.get("test") or "").strip(),
            )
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
                await viz_emit(
                    "hypothesis.generated",
                    {
                        "kind": c.hypothesis_type,
                        "description": (c.description or "")[:300],
                        "novelty": c.novelty_score,
                    },
                )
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

    0.6.0 Stage B: also persists hypothesis_type, test_predicate,
    surprise_source (migration 010). hypothesis_type defaults to
    'path_bridge' for legacy candidates that don't set it explicitly.
    test_predicate is the structured form of the LLM-emitted test the
    watcher uses for closed-loop grounding. surprise_source is the
    abductive-lineage marker populated by Stage C generators.
    """
    ids = []
    for c in candidates:
        row = await pool.fetchrow(
            """
            INSERT INTO symbol_hypotheses
                (description, path_nodes, path_edges,
                 novelty_score, plausibility, confidence, status,
                 seed_query, seed_node_ids, domain_context,
                 mechanism, test_description, surprise_level,
                 hypothesis_type, test_predicate, surprise_source,
                 horizon_at)
            VALUES ($1, $2::jsonb, $3::jsonb,
                    $4, $5, $6, 'speculative',
                    $7, $8::jsonb, $9,
                    $10, $11, $12,
                    $13, $14::jsonb, $15::jsonb,
                    -- Set at birth, from the predicate's own horizon, so the
                    -- deadline is the generator's claim rather than a global
                    -- sweep policy applied retrospectively. NULL when the test
                    -- is not falsifiable: silence must never refute a
                    -- hypothesis whose test could not have failed anyway.
                    $16)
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
            c.hypothesis_type or "path_bridge",
            json.dumps(c.test_predicate) if c.test_predicate else None,
            json.dumps(c.surprise_source) if c.surprise_source else None,
            predicate_horizon(c.test_predicate or {}, datetime.now(timezone.utc)),
        )
        ids.append(row["id"])
        log.info(f"  Stored hypothesis #{row['id']}: confidence={c.confidence:.2f}")

        # 0.6.0 Stage F: competitor detection at store time. Cheap
        # query (path_nodes overlap on the same hypothesis_type),
        # populates competes_with on both sides. Failures here are
        # decorative — the hypothesis is already stored.
        # Pass the just-inserted ID so the new row doesn't match itself
        # (codex P2, 0.6.0 final — self-Jaccard is always 1.0).
        try:
            if config.settings.hypothesis_competition_enabled and c.path_node_ids:
                competitors = await detect_competitors(
                    pool, c, exclude_id=row["id"],
                )
                if competitors:
                    await mark_competitors(pool, row["id"], competitors)
        except Exception as e:
            log.debug("competitor detection failed for #%d: %s", row["id"], e)
    return ids


async def expire_hypotheses_past_horizon(pool, *, event_emitter=None) -> dict:
    """Silence past the horizon refutes a FALSIFIABLE hypothesis.

    95.2% of 482 live hypotheses sat in `speculative` having simply never been
    revisited. They did not fail — nothing could make them fail, because a claim
    with no deadline is never wrong, only pending. A horizon turns absence of
    evidence into evidence.

    TWO GUARDS, both deliberate:

      * Only FALSIFIABLE hypotheses expire. If the generator never gave us an
        observation that could fail, silence tells us about the test rather than
        the claim, and expiring it would MANUFACTURE an error signal out of our
        own weakness instead of discovering one in the world.

      * Only hypotheses with NO confirming evidence at all. A claim that was
        partly borne out but never crossed the threshold is under-evidenced, not
        refuted; it stays speculative and keeps its horizon extended by the sweep
        that did find something.

    `closure_reason` records that this verdict came from silence, so a later
    reader can tell it apart from one contradicted by an observation. That
    distinction matters: refutation-by-silence is weaker evidence, and a future
    caller may reasonably choose not to apply LTD for it.
    """
    out = {"expired": 0, "skipped_unfalsifiable": 0}
    try:
        due = await pool.fetch(
            """
            SELECT id, description, test_predicate, evidence_confirming,
                   evidence_refuting, path_edges, horizon_at
            FROM symbol_hypotheses
            WHERE status = 'speculative'
              AND horizon_at IS NOT NULL
              AND horizon_at <= NOW()
            ORDER BY horizon_at
            LIMIT 200
            """)
    except Exception as e:  # noqa: BLE001 — a sweep must not break the cycle
        log.debug("horizon sweep unavailable: %s", e)
        out["unavailable"] = True
        return out

    for row in due:
        predicate = _coerce_predicate(row["test_predicate"])
        if not predicate.get("falsifiable"):
            # Should not be reachable — horizon_at is only set for falsifiable
            # predicates — but a hand-written or back-filled row could get here,
            # and silently refuting it would be the worst kind of wrong.
            out["skipped_unfalsifiable"] += 1
            continue
        if (row["evidence_confirming"] or 0) > 0:
            continue
        await update_hypothesis_status(
            pool, row["id"], "disputed", grounded_by=[],
            closure_reason="refuted_by_silence",
        )
        out["expired"] += 1
        await _emit_hypothesis_event(
            event_emitter, "hypothesis.disputed", row, [],
        )
        log.info("  Hypothesis %s refuted by silence past horizon: %s",
                 row["id"], (row["description"] or "")[:90])
    if out["expired"]:
        log.info("  Horizon sweep: %d refuted by silence", out["expired"])
    return out


async def lapse_hypotheses_no_longer_holding(pool, *, embedder=None,
                                             event_emitter=None) -> dict:
    """A grounded belief that stops holding has LAPSED, not been refuted.

    This is the distinction a terminal `status` could not express, and getting it
    wrong teaches the opposite of the lesson:

      * refuted — it never held. The belief was an error, so LTD is right: weaken
        the edges that suggested it.
      * lapsed — it held, and the world moved on. The belief was CORRECT when
        formed. Applying LTD here would punish edges for having been right, and
        would train the agent to distrust its own well-evidenced conclusions.

    So a lapse sets `valid_until` and leaves `status = 'grounded'` — the row now
    reads "this held from valid_from to valid_until" — and applies NO plasticity.
    Current belief is `status = 'grounded' AND valid_until IS NULL`, which is the
    bitemporal convention `symbol_edges` and the relational lane already use.

    Only `persistent` claims can lapse. A `point` claim asserted a single
    occurrence, and that occurrence does not stop having happened.
    """
    out = {"lapsed": 0, "checked": 0}
    try:
        held = await pool.fetch(
            """
            SELECT id, description, test_predicate, evidence_refuting,
                   valid_from, created_at
            FROM symbol_hypotheses
            WHERE status = 'grounded'
              AND valid_until IS NULL
              AND evidence_refuting >= $1
            ORDER BY evidence_refuting DESC
            LIMIT 100
            """,
            config.settings.hypothesis_refutation_threshold)
    except Exception as e:  # noqa: BLE001
        log.debug("lapse sweep unavailable: %s", e)
        out["unavailable"] = True
        return out

    for row in held:
        out["checked"] += 1
        predicate = _coerce_predicate(row["test_predicate"])
        if predicate.get("temporal_scope") != "persistent":
            continue
        await pool.execute(
            """
            UPDATE symbol_hypotheses
            SET valid_until = NOW(),
                closure_reason = 'lapsed_regime_change',
                evaluated_at = NOW()
            WHERE id = $1 AND valid_until IS NULL
            """, row["id"])
        out["lapsed"] += 1
        log.info("  Hypothesis %s LAPSED (held, no longer): %s",
                 row["id"], (row["description"] or "")[:90])
    if out["lapsed"]:
        log.info("  Lapse sweep: %d beliefs stopped holding (no LTD applied — "
                 "they were right when formed)", out["lapsed"])
    return out


async def revalidate_grounded_beliefs(
    pool, embedder, *, similarity: float | None = None,
    vllm_backends: list[str] | None = None, vllm_model: str | None = None,
) -> dict:
    """Re-check GROUNDED-current *persistent* beliefs for FRESH refuting evidence (T058).

    A grounded belief is never re-examined by auto_ground_hypotheses (speculative-only), so its
    ``evidence_refuting`` is frozen and ``lapse_hypotheses_no_longer_holding`` — which fires only on
    a grounded row with ``evidence_refuting >= hypothesis_refutation_threshold`` — can never trigger
    (zero ``lapsed_regime_change`` closures ever). This closes that loop: it runs the SAME evidence
    check to accumulate new refuting (and confirming) evidence on grounded-current beliefs, then
    leaves the terminal decision to the lapse sweep.

    ACCUMULATE-ONLY by design: it never transitions status and never applies plasticity. Grounding
    already applied LTP; a lapse is not a refutation (the belief held when formed), so applying LTD
    would punish edges for having been RIGHT. Only ``persistent`` beliefs are re-checked — a
    ``point`` claim asserted a single occurrence that cannot stop having happened, matching the
    lapse sweep's own guard. Fair-rotation ordered (``last_grounding_check_at``); per-cycle LIMIT;
    the LLM judge is used when enabled, with its own per-pass budget. Fail-open per row.
    """
    sim = (similarity if similarity is not None
           else config.settings.hypothesis_grounding_similarity)
    stats = {"checked": 0, "refuting_added": 0}

    llm_ctx: "_LLMGroundingBudget | None" = None
    backends = vllm_backends or config.settings.vllm_backends
    model = vllm_model or config.settings.vllm_model
    if config.settings.hypothesis_grounding_llm_enabled and backends and model:
        llm_ctx = _LLMGroundingBudget(
            backends=list(backends), model=model,
            remaining=config.settings.hypothesis_grounding_llm_max_per_cycle,
        )

    _cols = ("id, description, path_edges, path_nodes, created_at, test_predicate, "
             "evidence_confirming, evidence_refuting, evidence_ids, hypothesis_type")
    try:
        held = await pool.fetch(
            f"""
            SELECT {_cols}
            FROM symbol_hypotheses
            WHERE status = 'grounded' AND valid_until IS NULL
            ORDER BY last_grounding_check_at ASC NULLS FIRST, created_at ASC
            LIMIT $1
            """,
            config.settings.hypothesis_revalidate_max_per_cycle,
        )
    except Exception as e:  # noqa: BLE001 — a sweep must not break the cycle
        log.debug("revalidate sweep unavailable: %s", e)
        stats["unavailable"] = True
        return stats

    # Rows with nothing to accumulate get their fair-rotation stamp batched into ONE UPDATE at the
    # end (mirrors auto_ground_hypotheses) so a 100-row pass doesn't issue 100 writes.
    rotate_ids: list[int] = []
    for row in held:
        try:
            predicate = _coerce_predicate(row["test_predicate"])
            # Only persistent, predicate-driven beliefs can lapse; skip the rest.
            if not predicate.get("kind") or predicate.get("temporal_scope") != "persistent":
                rotate_ids.append(row["id"])
                continue
            stats["checked"] += 1
            seen_ids = _coerce_id_set(row["evidence_ids"])
            _confirming, refuting_count, new_evidence_ids = await _check_via_predicate(
                pool, embedder, row, predicate, sim, seen_ids, llm_ctx=llm_ctx)
            # Lapse is driven ONLY by refuting evidence. Ignore confirming entirely: a grounded
            # belief re-confirming itself is a no-op, and a bare-edge appearance predicate returns a
            # confirming hit EVERY pass (no id to dedup on) which would inflate evidence_confirming
            # unboundedly and churn a write each cycle. So evidence_confirming stays frozen at its
            # grounding value; only fresh refuting is accumulated.
            if refuting_count == 0:
                rotate_ids.append(row["id"])
                continue
            new_refuting = (row["evidence_refuting"] or 0) + refuting_count
            new_score = (row["evidence_confirming"] or 0) - 0.5 * new_refuting
            updated_seen_ids = sorted(set(seen_ids) | set(new_evidence_ids))
            # Guard on still-grounded-current so a concurrent lapse/transition isn't clobbered.
            # NO status change and NO plasticity here — the lapse sweep owns the terminal decision.
            await pool.execute(
                """
                UPDATE symbol_hypotheses
                SET evidence_refuting = $2, evidence_score = $3,
                    evidence_ids = $4::jsonb, last_grounding_check_at = NOW()
                WHERE id = $1 AND status = 'grounded' AND valid_until IS NULL
                """,
                row["id"], new_refuting, new_score, json.dumps(updated_seen_ids))
            stats["refuting_added"] += refuting_count
            log.info("  Belief #%d accrued %d fresh refuting (now %d/%d) — lapses if it crosses",
                     row["id"], refuting_count, new_refuting,
                     config.settings.hypothesis_refutation_threshold)
        except Exception as e:  # noqa: BLE001
            log.warning("revalidate_grounded_beliefs: row %s failed: %s",
                        row.get("id") if hasattr(row, "get") else row["id"], e)
            continue

    if rotate_ids:
        try:
            await pool.execute(
                "UPDATE symbol_hypotheses SET last_grounding_check_at = NOW() WHERE id = ANY($1)",
                rotate_ids)
        except Exception as e:  # noqa: BLE001
            log.debug("revalidate rotation stamp failed: %s", e)
    return stats


async def update_hypothesis_status(
    pool: asyncpg.Pool,
    hypothesis_id: int,
    status: str,
    grounded_by: list[int] | None = None,
    closure_reason: str | None = None,
    *,
    require_status: tuple[str, ...] | None = None,
) -> bool:
    """Transition hypothesis status: speculative → grounded | disputed | archived.

    Returns True iff the transition was actually applied. When ``require_status``
    is given the UPDATE is atomically guarded (``id`` AND ``status = ANY(...)``),
    so a row already resolved by an EARLIER in-batch decision — e.g. superseded
    by a competitor that grounded first this pass — is not re-transitioned from a
    later iteration's stale snapshot (T012). Without the guard, a superseded row
    could be re-grounded while still carrying ``superseded_by``, leaving status
    and the competition decision in contradiction. The verdict ledger is written
    only when the transition committed.

    Phase 0: this is the single choke point for every terminal transition, so
    it is where the verdict ledger is written. Instrumenting the two call sites
    inside auto_ground_hypotheses() instead missed the host-driven verdicts
    entirely — SymbolGraph.confirm_hypothesis / refute_hypothesis (api.py) come
    through here, and on a deployment where the host adjudicates evidence those
    are the ONLY channel that ever produces `disputed`. A ledger blind to them
    would have reported a confident refutation_rate of 0.0 while refutations
    were happening, which is the exact failure this whole phase exists to end.

    The ledger write happens AFTER the UPDATE and re-reads committed state, so
    the recorded evidence counts match the row rather than a stale pre-update
    snapshot.
    """
    tag = await pool.execute(
        """
        UPDATE symbol_hypotheses
        SET status = $2, grounded_by = $3::jsonb, evaluated_at = NOW(),
            closure_reason = COALESCE($4, closure_reason),
            -- A hypothesis that becomes grounded starts HOLDING now. Recorded
            -- here so "when did the agent come to believe this" is answerable, and so
            -- a later lapse has a start for its interval.
            valid_from = CASE WHEN $2 = 'grounded' AND valid_from IS NULL
                              THEN NOW() ELSE valid_from END
        WHERE id = $1
          AND ($5::text[] IS NULL OR status = ANY($5))
          -- T061: only a REAL transition (status actually changes) counts as applied, so a repeated
          -- grade of the same verdict is a no-op. Its LOAD-BEARING effect is gating the LTP/LTD in
          -- api.confirm/refute_hypothesis (which apply plasticity only when this returns True) — else a
          -- re-confirm re-strengthened the path edges each call, corrupting the learned weights. (The
          -- verdict LEDGER was already idempotent via record_verdict's ON CONFLICT DO NOTHING, so this
          -- guard isn't what dedups it.) A genuine regime change (grounded→disputed) still differs → applies.
          AND status IS DISTINCT FROM $2
        """,
        hypothesis_id,
        status,
        json.dumps(grounded_by) if grounded_by else None,
        closure_reason,
        list(require_status) if require_status else None,
    )
    # asyncpg returns a command tag "UPDATE <n>"; a fake/legacy pool returns
    # None → treat as applied (guard is a no-op there, preserving behaviour).
    applied = True
    if isinstance(tag, str):
        try:
            applied = int(tag.rsplit(" ", 1)[-1]) > 0
        except (ValueError, IndexError):
            applied = True
    if applied and status in TERMINAL_VERDICTS:
        await record_verdict(pool, hypothesis_id, status)
    return applied


# ── 0.6.0 Stage B: Closed test loop ──────────────────────────
#
# Replaces the 0.5.4 one-shot grounder with an accumulating two-outcome
# watcher that uses the structured test_predicate. The 0.5.4 grounder
# matched ANY LTM row above the similarity threshold and immediately
# transitioned the hypothesis to 'grounded' — one observation was enough,
# and refuting evidence was only consumed via the metadata.supports=false
# filter when checking for confirmations.
#
# The new flow:
#
#   1. For each speculative hypothesis with a test_predicate, dispatch
#      by predicate.kind:
#        ltm_observation     → embed predicate.ltm_query_hint, search
#                              LTM created after the hypothesis,
#                              accumulate confirming / refuting counts
#        edge_appearance     → check symbol_edges for a new edge of the
#                              predicted type between the anchors,
#                              created after the hypothesis
#        prediction_outcome  → defer to the prediction plugin's grounding
#                              (Stage C/D will wire this)
#   2. If predicate is missing or unparseable, fall back to the 0.5.4
#      legacy path (fuzzy similarity against description).
#   3. Accumulate evidence_confirming / evidence_refuting columns. The
#      hypothesis transitions:
#        confirming >= HYPOTHESIS_EVIDENCE_THRESHOLD  →  grounded
#        refuting   >= HYPOTHESIS_REFUTATION_THRESHOLD →  disputed
#        both above (rare) →  disputed (refutation wins; the system
#                             should believe the surprise)
#   4. On grounded: LTP on path edges + emit hypothesis.confirmed.
#      On disputed: LTD on path edges + emit hypothesis.disputed.
#
# User-locked defaults (Q2): both thresholds = 3. Slower learning.


@dataclass
class HypothesisGroundingStats:
    """Outcomes from one auto-grounding pass.

    0.6.0: extended with refutation/accumulation counters. confirmed
    and disputed are non-overlapping terminal-transition counts.
    accumulated_confirming/accumulated_refuting count *evidence
    increments* across all rows touched in the pass, not transitions —
    they're the "this pass found N supporting observations" signal.
    """
    checked: int = 0
    confirmed: int = 0
    disputed: int = 0
    superseded: int = 0  # 0.6.0 Stage F — competitors knocked out by grounded winners
    accumulated_confirming: int = 0
    accumulated_refuting: int = 0
    skipped_no_evidence: int = 0
    ltp_edges_applied: int = 0
    ltd_edges_applied: int = 0
    fallback_path_used: int = 0  # how many rows used the pre-0.6.0 fuzzy path


async def auto_ground_hypotheses(
    pool,
    embedder,
    *,
    similarity: float | None = None,
    min_age_hours: int | None = None,
    ttl_hours: int | None = None,
    event_emitter=None,
    hypothesis_ids: list[int] | None = None,
    vllm_backends: list[str] | None = None,
    vllm_model: str | None = None,
) -> HypothesisGroundingStats:
    """Two-outcome accumulating watcher closing the hypothesis loop.

    For each pending hypothesis, dispatches by test_predicate.kind to
    accumulate confirming or refuting evidence. Transitions to
    'grounded' (LTP) or 'disputed' (LTD) only after the configured
    threshold has been crossed — N=3 by default per user lock.

    Falls back to the 0.5.4 fuzzy similarity path when test_predicate
    is missing or malformed; in that mode only confirming evidence is
    counted (the legacy behaviour).

    Args:
        event_emitter: Optional async callable for emitting
            hypothesis.confirmed / hypothesis.disputed events.
            Bridge sets this to its drive_emit. None = no emission
            (test/standalone path).
        hypothesis_ids: TARGETED grounding (Phase-1 Uncertainty). When
            given, ground exactly these speculative hypotheses and
            BYPASS the min_age/ttl freshness window — a drive-triggered
            targeted verify grounds the specific hypothesis its concern
            named regardless of age (the age window is only relevant to
            the periodic sweep's ordering). The caller then reads
            stats.confirmed + stats.disputed to know whether the target
            committed a terminal transition (the discharge verdict).

    Returns HypothesisGroundingStats. The caller (dreamstate cycle /
    targeted verify) decides what to do with them.

    Defensive — failures inside the per-row loop log warnings and
    continue so one bad hypothesis doesn't take down the whole pass.
    """
    sim = (similarity if similarity is not None
           else config.settings.hypothesis_grounding_similarity)
    min_age = (min_age_hours if min_age_hours is not None
               else config.settings.hypothesis_grounding_min_age_hours)
    ttl = (ttl_hours if ttl_hours is not None
           else config.settings.hypothesis_grounding_ttl_hours)
    confirm_threshold = config.settings.hypothesis_evidence_threshold
    refute_threshold = config.settings.hypothesis_refutation_threshold
    stats = HypothesisGroundingStats()

    # Enhancement #1/#2: build the LLM-judge budget for this pass. None (→
    # embedding-only, byte-identical) unless the feature is enabled AND the
    # caller threaded LLM access through. Budget is per-pass (#2) and shared
    # across all rows via the per-row loop.
    llm_ctx: "_LLMGroundingBudget | None" = None
    backends = vllm_backends or config.settings.vllm_backends
    model = vllm_model or config.settings.vllm_model
    if config.settings.hypothesis_grounding_llm_enabled and backends and model:
        llm_ctx = _LLMGroundingBudget(
            backends=list(backends), model=model,
            remaining=config.settings.hypothesis_grounding_llm_max_per_cycle,
        )
    # T014: a SEPARATE per-pass budget shared across every winner's supersession
    # exclusivity judging (codex) — bounds worst-case LLM calls for the pass.
    exclusivity_budget = _ExclusivityBudget(
        remaining=config.settings.hypothesis_supersession_llm_max_per_cycle,
    )
    # T015: a distinct per-pass budget for lazy posterior-grouping exclusivity
    # judging, so it never starves supersession (which runs first per row).
    posterior_budget = _ExclusivityBudget(
        remaining=config.settings.hypothesis_supersession_llm_max_per_cycle,
    )

    _cols = ("id, description, path_edges, path_nodes, created_at, test_predicate, "
             "evidence_confirming, evidence_refuting, evidence_ids, hypothesis_type")
    try:
        if hypothesis_ids is not None:
            ids = [int(h) for h in hypothesis_ids]
            if not ids:
                return stats
            # Targeted: exactly these speculative hypotheses, age window bypassed.
            pending = await pool.fetch(
                f"SELECT {_cols} FROM symbol_hypotheses "
                "WHERE status = 'speculative' AND id = ANY($1::bigint[]) "
                "ORDER BY id ASC",
                ids,
            )
        else:
            pending = await pool.fetch(
                f"""
                SELECT {_cols}
                FROM symbol_hypotheses
                WHERE status = 'speculative'
                  AND created_at < NOW() - make_interval(hours => $1)
                  AND created_at > NOW() - make_interval(hours => $2)
                ORDER BY last_grounding_check_at ASC NULLS FIRST, created_at ASC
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
            # Codex P1 dedupe: pull the set of evidence IDs already
            # counted for this hypothesis. Watcher functions exclude
            # these so the same observation can't be re-counted toward
            # the threshold across multiple cycles.
            seen_ids = _coerce_id_set(row.get("evidence_ids") if hasattr(row, "get")
                                       else row["evidence_ids"])

            predicate = _coerce_predicate(row["test_predicate"])
            if predicate.get("kind"):
                confirming_count, refuting_count, new_evidence_ids = (
                    await _check_via_predicate(
                        pool, embedder, row, predicate, sim, seen_ids,
                        llm_ctx=llm_ctx,
                    )
                )
            else:
                stats.fallback_path_used += 1
                confirming_count, refuting_count, new_evidence_ids = (
                    await _check_via_fuzzy_fallback(
                        pool, embedder, row, sim, seen_ids,
                    )
                )

            if confirming_count == 0 and refuting_count == 0:
                stats.skipped_no_evidence += 1
                continue

            stats.accumulated_confirming += confirming_count
            stats.accumulated_refuting += refuting_count

            # Update accumulated counts + evidence_score + the seen-ids
            # set on the row. The seen-ids union is what prevents
            # re-counting on subsequent cycles.
            new_confirming = (row["evidence_confirming"] or 0) + confirming_count
            new_refuting = (row["evidence_refuting"] or 0) + refuting_count
            new_score = new_confirming - 0.5 * new_refuting
            updated_seen_ids = sorted(set(seen_ids) | set(new_evidence_ids))
            await pool.execute(
                """
                UPDATE symbol_hypotheses
                SET evidence_confirming = $2,
                    evidence_refuting = $3,
                    evidence_score = $4,
                    evidence_ids = $5::jsonb
                WHERE id = $1
                """,
                row["id"], new_confirming, new_refuting, new_score,
                json.dumps(updated_seen_ids),
            )
            evidence_ids = new_evidence_ids

            # Transition rules: refutation wins ties (the surprise is
            # the more informative signal — believe the negative).
            should_dispute = new_refuting >= refute_threshold
            should_ground = (
                new_confirming >= confirm_threshold and not should_dispute
            )

            if should_dispute:
                # T012: guard on still-`speculative`. A row an earlier iteration
                # this pass already superseded/resolved must not be re-transitioned
                # from this stale snapshot — skip its side-effects when the guarded
                # UPDATE is a no-op.
                disputed_ok = await update_hypothesis_status(
                    pool, row["id"], "disputed", grounded_by=evidence_ids,
                    require_status=("speculative",),
                )
                if disputed_ok:
                    stats.disputed += 1
                    # NB the verdict ledger is written by update_hypothesis_status
                    # above — the choke point every transition path shares. Do not
                    # re-add a write here: it would use this loop's stale
                    # pre-UPDATE row and record evidence_confirming=0.
                    ltd_count = await _apply_plasticity(pool, row, apply_ltd=True)
                    stats.ltd_edges_applied += ltd_count
                    await _emit_hypothesis_event(
                        event_emitter, "hypothesis.disputed", row, evidence_ids,
                    )
                    log.info(
                        "Hypothesis #%d disputed: %d refuting evidence (threshold=%d)",
                        row["id"], new_refuting, refute_threshold,
                    )
                else:
                    log.debug("Hypothesis #%d already resolved; skipping stale dispute",
                              row["id"])
            elif should_ground:
                grounded_ok = await update_hypothesis_status(
                    pool, row["id"], "grounded", grounded_by=evidence_ids,
                    require_status=("speculative",),
                )
                if grounded_ok:
                    stats.confirmed += 1
                    ltp_count = await _apply_plasticity(pool, row, apply_ltd=False)
                    stats.ltp_edges_applied += ltp_count
                    await _emit_hypothesis_event(
                        event_emitter, "hypothesis.confirmed", row, evidence_ids,
                    )
                    # 0.6.0 Stage F: a grounded hypothesis supersedes its
                    # competitors. T014: only competitors judged MUTUALLY
                    # EXCLUSIVE with the winner (an LLM call, conservative when
                    # unavailable) — compatible claims over the same nodes are
                    # kept. Superseded rows do NOT get LTD (they lost to a
                    # better-evidenced explanation, not shown wrong).
                    if config.settings.hypothesis_competition_enabled:
                        superseded = await supersede_competitors(
                            pool, row["id"],
                            vllm_backends=backends, vllm_model=model,
                            exclusivity_budget=exclusivity_budget,
                        )
                        if superseded:
                            stats.superseded += superseded
                    log.info(
                        "Hypothesis #%d grounded: %d confirming evidence (threshold=%d)",
                        row["id"], new_confirming, confirm_threshold,
                    )
                else:
                    log.debug("Hypothesis #%d already resolved; skipping stale ground",
                              row["id"])
            else:
                # Below threshold — accumulating but not transitioning.
                # The state lives in the DB; next pass continues.
                log.debug(
                    "Hypothesis #%d: confirming=%d refuting=%d (need %d/%d)",
                    row["id"], new_confirming, new_refuting,
                    confirm_threshold, refute_threshold,
                )

        except Exception as e:
            log.warning("auto_ground_hypotheses: row %s failed: %s",
                        row.get("id"), e)
            continue

    # A4/T015: ONE idempotent full recompute of competitor posteriors over the
    # exclusivity graph, AFTER all this pass's transitions + supersessions — it
    # re-derives every row's posterior from current state (judging any unjudged
    # rows within the shared per-pass budget), so no per-transition bookkeeping
    # can leave a stale or missed value. Best-effort; never blocks grounding.
    if config.settings.hypothesis_posterior_enabled:
        await recompute_exclusivity_posteriors(
            pool, vllm_backends=backends, vllm_model=model,
            exclusivity_budget=posterior_budget,
        )

    # Fair-rotation stamp: mark EVERY row pulled this pass as checked-now —
    # evidence found or not, and even if the per-row body threw above. The
    # periodic sweep orders by last_grounding_check_at (NULLS FIRST), so
    # stamping the whole batch guarantees the next pass rotates to different
    # rows instead of re-checking the same un-groundable oldest batch forever
    # (the head-of-line starvation this column was added to fix, migration 029).
    # One batched UPDATE rather than per-row so a 100-row no-evidence pass
    # doesn't add 100 writes.
    checked_ids = [r["id"] for r in pending]
    if checked_ids:
        try:
            await pool.execute(
                "UPDATE symbol_hypotheses SET last_grounding_check_at = NOW() "
                "WHERE id = ANY($1::bigint[])",
                checked_ids,
            )
        except Exception as e:
            # Non-fatal: the pass still did its grounding work; a failed stamp
            # only means this batch isn't de-prioritised next cycle.
            log.warning("auto_ground_hypotheses: rotation stamp failed: %s", e)

    if stats.checked:
        log.info(
            "Hypothesis auto-grounding: %d checked, %d grounded, %d disputed, "
            "%d accumulated confirming, %d accumulated refuting, %d no-evidence, "
            "%d via fallback path",
            stats.checked, stats.confirmed, stats.disputed,
            stats.accumulated_confirming, stats.accumulated_refuting,
            stats.skipped_no_evidence, stats.fallback_path_used,
        )
    return stats


def _coerce_id_set(raw) -> set[int]:
    """Decode the evidence_ids JSONB column to a set of ints.

    Defensive against the same encoding variations as _coerce_predicate
    (asyncpg may return dict, str, or list depending on path)."""
    if raw is None:
        return set()
    if isinstance(raw, list):
        return {int(x) for x in raw if isinstance(x, (int, str)) and str(x).isdigit()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return _coerce_id_set(parsed)
        except Exception:
            return set()
    return set()


def _coerce_predicate(raw) -> dict:
    """Decode test_predicate from the DB row.

    asyncpg returns JSONB as dict directly, but if the column was
    written via raw SQL it can come back as str. Defensive coercion
    keeps the watcher honest.
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


# ── Enhancement #1/#2: LLM-judged grounding tier (mirrors prediction plugin) ──
#
# The embedding-only path counts any LTM row above the cosine gate as CONFIRMING
# (unless it carries an explicit metadata.supports=false tag). Cosine similarity
# is topical, not entailment — a memory "X does NOT raise Y" is highly similar to
# watch_for "X raises Y" yet should REFUTE. It also under-yields: abstract claims
# rarely clear the strict 0.6 gate (the prediction plugin hit the same wall and
# added exactly this judge — see prediction._llm_judge_grounding).
#
# When hypothesis_grounding_llm_enabled (default ON — see the config field for the
# A/B that justified the default), _check_ltm_observation casts a WIDE net
# (loose candidate floor) and lets the LLM classify each candidate memory as
# confirms / refutes / irrelevant, per-candidate so it plugs into the existing
# accumulation + threshold + dedupe machinery unchanged. Cost is bounded by a
# per-pass budget (#2). Disabled, or on any judge failure, or where no vLLM
# backend is wired → the embedding-only path runs (the pre-2026-09-14 behaviour).

_GROUNDING_JUDGE_PROMPT = """\
You are grounding a speculative hypothesis against the agent's memory, using ONLY \
memory entries recorded AFTER the hypothesis was formed.

HYPOTHESIS
  {hypothesis}
{watch_line}
CANDIDATE MEMORY ENTRIES (most similar first):
{evidence}

For EACH numbered memory, judge how it bears on the hypothesis:
- "confirms":    the memory is evidence the hypothesis is TRUE.
- "refutes":     the memory is evidence the hypothesis is FALSE (or the opposite holds).
- "irrelevant":  the memory is merely on a similar topic and establishes neither.

Be strict — use "confirms"/"refutes" ONLY when the memory clearly supports that verdict.

Respond with ONLY JSON:
{{"judgments": [{{"index": <1-based memory number>, "verdict": "confirms"|"refutes"|"irrelevant"}}]}}"""

_GROUNDING_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "verdict": {
                        "type": "string",
                        "enum": ["confirms", "refutes", "irrelevant"],
                    },
                },
                "required": ["index", "verdict"],
            },
        },
    },
    "required": ["judgments"],
}


@dataclass
class _LLMGroundingBudget:
    """Carries LLM access + the per-pass call budget (#2) through the per-row
    grounding loop. `remaining` is decremented on each judge call; when it hits
    0 the remaining rows fall through to the embedding-only path."""
    backends: list[str]
    model: str
    remaining: int


async def _llm_judge_hypothesis_evidence(
    budget: _LLMGroundingBudget,
    *,
    hypothesis: str,
    watch_for: str,
    candidates: list,
) -> tuple[list[int], list[int]] | None:
    """LLM classifies each candidate memory as confirms/refutes/irrelevant.

    Returns (confirming_ids, refuting_ids) or None on failure (caller then
    falls back to the embedding-only path). An explicit metadata.supports=false
    tag hard-overrides the LLM to refuting — an operator/agent assertion beats a
    model judgment.
    """
    if not budget.backends or not candidates:
        return None
    evidence = "\n".join(
        f"{i}. {str(c.get('content', ''))[:300]}" for i, c in enumerate(candidates, 1)
    )
    watch_line = f"  Expected confirming observation: {watch_for}\n" if watch_for else ""
    prompt = _GROUNDING_JUDGE_PROMPT.format(
        hypothesis=hypothesis, watch_line=watch_line, evidence=evidence,
    )
    try:
        async with httpx.AsyncClient() as client:
            async with viz_llm("hypothesis", REGION_PARIETAL, model=budget.model):
                resp = await client.post(
                    f"{budget.backends[0]}/chat/completions",
                    json={
                        "model": budget.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        "max_tokens": 256,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "hypothesis_grounding_judgment",
                                "schema": _GROUNDING_JUDGE_SCHEMA,
                            },
                        },
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=budget.model)
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        judgments = json.loads(content).get("judgments") or []
    except Exception as e:
        log.warning("  Hypothesis LLM grounding judge failed: %s", e)
        return None

    confirming_ids: list[int] = []
    refuting_ids: list[int] = []
    by_index = {i: c for i, c in enumerate(candidates, 1)}
    seen_local: set[int] = set()
    for j in judgments:
        try:
            idx = int(j.get("index"))
        except (TypeError, ValueError):
            continue
        cand = by_index.get(idx)
        if cand is None or cand["id"] in seen_local:
            continue
        seen_local.add(cand["id"])
        # Explicit refutation tag wins over the model verdict.
        if _supports_is_false(cand.get("metadata")):
            refuting_ids.append(cand["id"])
            continue
        verdict = str(j.get("verdict") or "").lower()
        if verdict == "confirms":
            confirming_ids.append(cand["id"])
        elif verdict == "refutes":
            refuting_ids.append(cand["id"])
        # "irrelevant" → counted as neither (the whole point of the judge)
    return confirming_ids, refuting_ids


# ── T014: LLM exclusivity judge for supersession ──────────────────────────────

_EXCLUSIVITY_JUDGE_PROMPT = """\
Several hypotheses concern the SAME entities. Decide, for each numbered rival, \
its relationship to the PRIMARY hypothesis.

PRIMARY HYPOTHESIS
  {winner}

RIVAL HYPOTHESES (same entities):
{rivals}

For EACH numbered rival, judge its relationship to the PRIMARY:
- "exclusive":  the two CANNOT both be true — mutually-exclusive ALTERNATIVES \
(e.g. opposite direction of the same effect, or incompatible competing mechanisms \
for the same outcome).
- "compatible": the two CAN both be true at once — different, co-existing claims \
about the same entities (e.g. distinct non-conflicting mechanisms, or effects on \
different aspects).

Only "exclusive" rivals are true alternatives to the PRIMARY. When unsure, answer \
"compatible" — do not call two claims exclusive unless they genuinely conflict.

Respond with ONLY JSON:
{{"judgments": [{{"index": <1-based rival number>, "relation": "exclusive"|"compatible"}}]}}"""

_EXCLUSIVITY_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "relation": {
                        "type": "string",
                        "enum": ["exclusive", "compatible"],
                    },
                },
                "required": ["index", "relation"],
            },
        },
    },
    "required": ["judgments"],
}


# Rivals judged per LLM call. detect_competitors can return up to 200 rivals;
# one call for all of them would overrun a fixed response budget and truncate
# the JSON (codex). Chunk so each call's response stays bounded.
_EXCLUSIVITY_CHUNK = 10


@dataclass
class _ExclusivityBudget:
    """Per-grounding-pass cap on exclusivity-judge calls, SHARED across every
    winner in the pass (codex). `remaining` is decremented per chunk call; at 0
    the remaining rivals are conservatively retained (not superseded)."""
    remaining: int


# A supersession decision must see the WHOLE claim: a trailing condition or
# scope restriction is exactly what can make two apparently-opposing claims
# compatible. Descriptions are short in practice (live max 564, avg 335) so send
# them in full; a pathologically long claim (winner or rival) is conservatively
# NOT judged — an oversized rival survives, an oversized winner supersedes none.
_EXCL_MAX_DESC = 4000


async def _exclusivity_judge_call(
    backends: list[str], model: str, winner_desc, chunk: list[dict],
) -> set[int] | None:
    """One LLM call judging a BOUNDED chunk of rivals. Returns the exclusive ids
    in the chunk, or None on error. Response budget scales with the chunk size
    so the JSON is never truncated."""
    winner_text = str(winner_desc or "")
    if len(winner_text) > _EXCL_MAX_DESC:
        # Can't see the winner's full claim → supersede none of its rivals.
        return set()
    # Only judge rivals whose full claim fits; oversized rivals are omitted and
    # therefore never end up in the exclusive set (they survive).
    fit = [c for c in chunk
           if len(str(c.get("description") or "")) <= _EXCL_MAX_DESC]
    if not fit:
        return set()
    rivals = "\n".join(
        f"{i}. {str(c.get('description') or '')}"
        for i, c in enumerate(fit, 1)
    )
    prompt = _EXCLUSIVITY_JUDGE_PROMPT.format(winner=winner_text, rivals=rivals)
    try:
        async with httpx.AsyncClient() as client:
            async with viz_llm("hypothesis", REGION_PARIETAL, model=model):
                resp = await client.post(
                    f"{backends[0]}/chat/completions",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        # ~24 tokens per rival's JSON judgment + wrapper.
                        "max_tokens": 64 + len(chunk) * 24,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "hypothesis_exclusivity_judgment",
                                "schema": _EXCLUSIVITY_JUDGE_SCHEMA,
                            },
                        },
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=model)
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        judgments = json.loads(content).get("judgments") or []
    except Exception as e:
        log.warning("  Hypothesis LLM exclusivity judge failed: %s", e)
        return None
    by_index = {i: c["id"] for i, c in enumerate(fit, 1)}
    exclusive: set[int] = set()
    answered: set[int] = set()
    for j in judgments:
        try:
            idx = int(j.get("index"))
        except (TypeError, ValueError):
            continue
        if idx not in by_index:
            continue
        rel = str(j.get("relation") or "").lower()
        if rel not in ("exclusive", "compatible"):
            continue
        answered.add(idx)
        if rel == "exclusive":
            exclusive.add(by_index[idx])
    # Coverage check: every rival we SENT must come back with a valid verdict.
    # A response that silently omits some rivals is treated as a chunk failure
    # (→ None → the row stays unjudged and is retried) rather than being cached
    # as a complete judgment over competitors that were never examined (codex).
    if answered != set(by_index):
        return None
    return exclusive


async def _llm_judge_exclusivity(
    backends: list[str], model: str, winner_desc, competitors: list[dict],
    *, budget: "_ExclusivityBudget | None" = None,
) -> tuple[set[int] | None, bool]:
    """Ask the LLM which competitors are MUTUALLY EXCLUSIVE with the winning
    hypothesis (T014). `competitors` is a list of dicts with 'id' + 'description'.

    Returns ``(exclusive_ids | None, complete)``:
      * exclusive_ids — the union of ids judged exclusive (compatible/unsure
        rivals omitted so they survive), or None when nothing could be judged at
        all (no backend / budget, or EVERY attempted chunk errored).
      * complete — True iff EVERY chunk was attempted AND succeeded. False when a
        chunk errored or was skipped because the shared per-pass budget ran out,
        so the caller can keep the confirmed edges but leave the row eligible for
        a later retry of its un-examined competitors (codex) rather than caching
        an incomplete judgment as final.

    Judges in bounded chunks; a chunk that errors or is budget-skipped contributes
    nothing (its rivals survive — conservative). Empty competitor list →
    ``(set(), True)``."""
    if not competitors:
        return set(), True
    if not backends or not model:
        return None, False
    exclusive: set[int] = set()
    any_ok = False
    complete = True
    for start in range(0, len(competitors), _EXCLUSIVITY_CHUNK):
        if budget is not None:
            if budget.remaining <= 0:
                complete = False  # budget-skipped → unexamined rivals remain
                break
            budget.remaining -= 1
        chunk = competitors[start:start + _EXCLUSIVITY_CHUNK]
        result = await _exclusivity_judge_call(backends, model, winner_desc, chunk)
        if result is None:
            complete = False  # chunk errored → these rivals un-examined
            continue
        any_ok = True
        exclusive |= result
    return (exclusive if any_ok else None), complete


# ── T015: LLM partition of a competition set into DISJOINT exclusive groups ────

# The whole set is partitioned in ONE call (a partition can't be chunked), so
# bound the input: components larger than this, or with an over-long claim, are
# left unjudged this pass (posterior NULL — conservative) rather than truncated.
_PARTITION_MAX_CLAIMS = 40

_PARTITION_PROMPT = """\
The following hypotheses all concern the SAME entities. Partition them into GROUPS
so that:
- within a group, the hypotheses are MUTUALLY EXCLUSIVE — at most one can be true
  (e.g. opposite directions of the same effect, or incompatible mechanisms for the
  same outcome); and
- hypotheses in DIFFERENT groups are COMPATIBLE — they can hold at the same time.

A hypothesis that conflicts with none of the others forms its own single-member
group. When unsure whether two genuinely conflict, put them in SEPARATE groups —
do not force compatible claims to compete.

HYPOTHESES:
{claims}

Respond with ONLY JSON — a partition of the 1-based indices, every index from 1 to \
{n} appearing in EXACTLY one group:
{{"groups": [[<indices>], [<indices>], ...]}}"""

_PARTITION_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "integer"}},
        },
    },
    "required": ["groups"],
}


async def _llm_partition_exclusive_groups(
    backends: list[str], model: str, claims: list[dict],
) -> list[list[int]] | None:
    """Ask the LLM to partition `claims` (dicts with 'id' + 'description') into
    DISJOINT groups of mutually-exclusive alternatives (T015).

    Returns a list of id-groups (a valid partition — every claim in exactly one
    group), or None on any error, oversize input, or a response that is not a
    valid, total, disjoint partition of the claims (→ leave unjudged, retry). A
    single claim → one singleton group."""
    if not claims:
        return []
    if not backends or not model:
        return None
    if len(claims) > _PARTITION_MAX_CLAIMS:
        return None  # too large to partition reliably in one call — defer
    if any(len(str(c.get("description") or "")) > _EXCL_MAX_DESC for c in claims):
        return None  # a claim we can't show in full — don't guess its grouping
    if len(claims) == 1:
        return [[int(claims[0]["id"])]]     # trivial partition, no LLM needed
    numbered = "\n".join(
        f"{i}. {str(c.get('description') or '')}" for i, c in enumerate(claims, 1))
    prompt = _PARTITION_PROMPT.format(claims=numbered, n=len(claims))
    try:
        async with httpx.AsyncClient() as client:
            async with viz_llm("hypothesis", REGION_PARIETAL, model=model):
                resp = await client.post(
                    f"{backends[0]}/chat/completions",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        "max_tokens": 64 + len(claims) * 8,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "hypothesis_exclusive_partition",
                                "schema": _PARTITION_SCHEMA,
                            },
                        },
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=model)
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        groups_raw = json.loads(content).get("groups") or []
    except Exception as e:
        log.warning("  Hypothesis LLM exclusivity partition failed: %s", e)
        return None
    if not isinstance(groups_raw, list):
        return None
    by_index = {i: int(c["id"]) for i, c in enumerate(claims, 1)}
    out: list[list[int]] = []
    seen: set[int] = set()
    for g in groups_raw:
        if not isinstance(g, list):      # malformed shape (e.g. {"groups":[1,2]})
            return None
        members: list[int] = []
        for idx in g:
            try:
                idx = int(idx)
            except (TypeError, ValueError):
                return None
            cid = by_index.get(idx)
            if cid is None or idx in seen:       # unknown index or duplicate → invalid
                return None
            seen.add(idx)
            members.append(cid)
        if members:
            out.append(members)
    if seen != set(by_index):                    # not a TOTAL partition → invalid
        return None
    return out


def _supports_is_false(metadata) -> bool:
    """True when an LTM row carries an explicit metadata.supports=false tag
    (written via observe_hypothesis_evidence(supports=False))."""
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            return False
    return isinstance(metadata, dict) and metadata.get("supports") is False


# ── T009: exclude self-authored evidence ──────────────────────────────────────
# Every stored hypothesis is dual-written into the journal (entry_type
# 'hypothesis') and core consolidation promotes those into
# nmem_long_term_memory carrying source_journal_id. Without a provenance
# filter a hypothesis's own restated claim comes back as its "confirmation" —
# grounding on itself. This SQL fragment excludes any LTM row whose originating
# journal entry is a hypothesis. Reused verbatim across every LTM evidence
# fetch (all reference the bare table `nmem_long_term_memory`, so the
# correlated subquery binds without an alias).
_SELF_AUTHORED_EXCLUSION_SQL = (
    " AND NOT EXISTS ("
    "SELECT 1 FROM nmem_journal_entries j "
    "WHERE j.id = nmem_long_term_memory.source_journal_id "
    "AND j.entry_type = 'hypothesis')"
)


def _self_authored_clause() -> str:
    """The self-authored exclusion clause, or '' when disabled (restoring the
    exact pre-T009 SQL). Read fresh per call so the flag can be toggled live."""
    if config.settings.hypothesis_grounding_exclude_self_authored:
        return _SELF_AUTHORED_EXCLUSION_SQL
    return ""


def _foreign_annotation_clause(param_idx: int) -> str:
    """SQL that excludes targeted annotations for OTHER hypotheses BEFORE the
    LIMIT (T011, codex round 2). Filtering foreign rows only in Python — after
    the SQL LIMIT — let a burst of high-similarity annotations for a competing
    hypothesis fill the top-K and push this hypothesis's genuine evidence below
    the cutoff, starving grounding permanently (fair rotation refetches the same
    top-K). ${param_idx} binds the current hypothesis id (compared as text).

    Keeps: untagged rows (NULL metadata or no hypothesis_id key) and annotations
    for THIS hypothesis. Drops: annotations whose hypothesis_id differs."""
    return (
        f" AND NOT (metadata IS NOT NULL AND metadata ? 'hypothesis_id' "
        f"AND metadata->>'hypothesis_id' <> ${param_idx}::text)"
    )


def _annotation_is_foreign(metadata, hypothesis_id) -> bool:
    """T011: True when an LTM row is a targeted evidence annotation
    (observe_hypothesis_evidence writes metadata.hypothesis_id) for a
    DIFFERENT hypothesis than the one being evaluated.

    Such a row's explicit supports polarity is meaningful only to its named
    hypothesis; before this guard, a refutation tagged for hypothesis 999
    refuted any topically-similar hypothesis the similarity search surfaced
    (e.g. refuting "X lowers Y" also disputed the correct competitor "X raises
    Y"). Targeted annotations are private to their hypothesis — foreign ones
    are skipped entirely (neither confirm nor refute). Untagged observations
    (metadata has no hypothesis_id) are unaffected."""
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            return False
    if not isinstance(metadata, dict):
        return False
    hid = metadata.get("hypothesis_id")
    return hid is not None and hid != hypothesis_id


def _parse_source_ids(raw) -> list:
    """Coerce an edge's source_ids JSONB into a list of source-ref dicts."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    return raw if isinstance(raw, list) else []


async def _independent_source_ids(pool, ids: set[int], after) -> set[int]:
    """Filter a set of edge-attesting source LTM ids to those that count as
    independent grounding evidence: real LTM rows recorded AFTER the hypothesis
    (`after` = its created_at) — the same post-hypothesis cutoff every LTM
    grounding path applies, so an edge minted now from OLD memories (backlog /
    re-extraction) can't instantly ground a hypothesis with pre-existing
    observations (codex round 4) — and, when enabled, not self-authored
    hypothesis restatements (T009). Returns the empty set for empty input."""
    if not ids:
        return ids
    # The date cutoff is the grounding contract and always applies; the
    # self-authored exclusion is flag-gated.
    excl = ""
    if config.settings.hypothesis_grounding_exclude_self_authored:
        excl = (
            " AND NOT EXISTS ("
            "SELECT 1 FROM nmem_journal_entries j "
            "WHERE j.id = l.source_journal_id "
            "AND j.entry_type = 'hypothesis')"
        )
    rows = await pool.fetch(
        f"""
        SELECT l.id
        FROM nmem_long_term_memory l
        WHERE l.id = ANY($1::bigint[])
          AND l.created_at > $2{excl}
        """,
        list(ids), after,
    )
    return {r["id"] for r in rows}


def _evidence_pass_cap() -> int:
    """Per-pass COUNT cap for the evidence checkers (T115). Sized to the grounding thresholds, because
    rows past the cap are marked seen (spent permanently): a cap below the threshold would discard genuine
    evidence a higher threshold still needs, so a hypothesis with exactly-threshold same-batch evidence and
    no later arrivals would never ground/dispute. Uses the larger of the confirm/refute thresholds (one cap
    bounds both sides), floored at 3 to preserve the historical minimum for low thresholds."""
    return max(3, int(config.settings.hypothesis_evidence_threshold),
               int(config.settings.hypothesis_refutation_threshold))


async def _check_via_predicate(
    pool, embedder, row, predicate: dict, sim: float, seen_ids: set[int],
    llm_ctx: "_LLMGroundingBudget | None" = None,
) -> tuple[int, int, list[int]]:
    """Dispatch by predicate.kind. Returns (confirming, refuting,
    new_ids). new_ids excludes anything in seen_ids — codex P1 dedupe."""
    kind = predicate.get("kind", "")
    polarity = predicate.get("polarity", "confirms")

    if kind == "ltm_observation":
        return await _check_ltm_observation(
            pool, embedder, row, predicate, sim, polarity, seen_ids,
            llm_ctx=llm_ctx,
        )
    if kind == "edge_appearance":
        return await _check_edge_appearance(pool, row, predicate, polarity, seen_ids)
    if kind == "prediction_outcome":
        return await _check_prediction_outcome(pool, row, predicate, polarity, seen_ids)
    return 0, 0, []


async def _check_prediction_outcome(
    pool, row, predicate: dict, polarity: str, seen_ids: set[int],
) -> tuple[int, int, list[int]]:
    """Grade a prediction_outcome hypothesis by the resolution of PREDICTIONS about the same causal
    territory (T060). Previously a no-op, so these hypotheses stayed speculative forever.

    LINK by node overlap: a symbol_prediction whose `outcome_node_id` or `causal_path_nodes`
    intersects the hypothesis's `path_nodes` is "about" this hypothesis (the predicates carry no
    prediction_id — the generator emits watch_for-style predicates with a node path). A CONFIRMED
    prediction is confirming evidence; a REFUTED one is refuting — flipped when polarity='refutes'
    (a hypothesis framed as a negation). Only predictions RESOLVED AFTER the hypothesis formed count
    (a forward test, mirroring the LTM path's created_at filter), deduped by prediction id via
    seen_ids so each prediction is counted once across cycles, and capped per pass like the others.

    NB: for a prediction_outcome hypothesis, evidence_ids/seen_ids therefore hold PREDICTION ids —
    this kind never uses the LTM-id path, so there is no id-space collision with ltm_observation.
    """
    raw_nodes = row["path_nodes"]
    if isinstance(raw_nodes, str):
        try:
            raw_nodes = json.loads(raw_nodes)
        except Exception:
            raw_nodes = []
    node_ids = [int(n) for n in (raw_nodes or []) if str(n).lstrip("-").isdigit()]
    if not node_ids:
        return 0, 0, []
    try:
        preds = await pool.fetch(
            """
            SELECT id, status
            FROM symbol_predictions
            WHERE status IN ('confirmed', 'refuted')
              AND resolved_at IS NOT NULL
              AND resolved_at > $2
              AND (outcome_node_id = ANY($1::bigint[])
                   OR EXISTS (
                       -- Guard jsonb_typeof: jsonb_array_elements_text raises on a non-array value,
                       -- which would fail the WHOLE query (caught, but then this hypothesis never
                       -- grounds). causal_path_nodes is always an array in practice; be defensive.
                       SELECT 1 FROM jsonb_array_elements_text(
                           CASE WHEN jsonb_typeof(causal_path_nodes) = 'array'
                                THEN causal_path_nodes ELSE '[]'::jsonb END) AS t(n)
                       WHERE n ~ '^[0-9]+$' AND n::bigint = ANY($1::bigint[])))
            ORDER BY resolved_at DESC
            LIMIT 20
            """,
            node_ids, row["created_at"],
        )
    except Exception as e:  # noqa: BLE001 — a watcher failure must not break the pass
        log.debug("  prediction_outcome check failed for #%s: %s", row["id"], e)
        return 0, 0, []

    confirming_ids: list[int] = []
    refuting_ids: list[int] = []
    for p in preds:
        if p["id"] in seen_ids:
            continue
        confirmed = p["status"] == "confirmed"
        # polarity flips the mapping: for a negation hypothesis a CONFIRMED prediction REFUTES it.
        if confirmed != (polarity == "refutes"):
            confirming_ids.append(p["id"])
        else:
            refuting_ids.append(p["id"])
    # T115: cap the COUNT per pass (sized to the thresholds — see _evidence_pass_cap), but return EVERY
    # evaluated prediction id (even those past the cap) so the caller marks them seen — else a dropped one
    # is re-counted next cycle. Predictions have terminal status so this is confirming-side re-count
    # inflation rather than a polarity flip, but same root.
    cap = _evidence_pass_cap()
    return len(confirming_ids[:cap]), len(refuting_ids[:cap]), confirming_ids + refuting_ids


async def _check_ltm_observation(
    pool, embedder, row, predicate: dict, sim: float, polarity: str,
    seen_ids: set[int], *, llm_ctx: "_LLMGroundingBudget | None" = None,
) -> tuple[int, int, list[int]]:
    """Embed the watch_for phrase, search LTM, count by polarity.

    Two tiers (enhancement #1): when an llm_ctx with remaining budget is
    provided, first cast a WIDE net at the loose candidate floor and let the
    LLM classify each candidate as confirms/refutes/irrelevant — this yields
    on abstract claims the strict cosine gate misses AND separates confirming
    from refuting/on-topic. If the LLM tier doesn't run (budget spent, no loose
    candidates, disabled) or fails, fall through to the embedding-only path.

    Embedding-only path (default + fallback):
    polarity='confirms' (the default): matches count as confirming.
    polarity='refutes' (for hypotheses framed as negations like "X
    does NOT cause Y"): matches count as refuting — the watch_for
    is the thing whose presence would refute the hypothesis.

    The 0.5.4 metadata.supports=false filter is preserved but
    repurposed: explicit refutation tags written via
    observe_hypothesis_evidence(supports=False) now feed evidence_refuting
    directly, regardless of the predicate's polarity.
    """
    query_text = predicate.get("ltm_query_hint") or predicate.get("watch_for") or ""
    if not query_text:
        return 0, 0, []
    emb = embedder.embed(query_text)
    # T009: drop the agent's own hypothesis restatements from every evidence
    # fetch below (see _self_authored_clause). '' when disabled → prior SQL.
    excl = _self_authored_clause()

    # Confirming/refuting partitions accumulate across the tiers below. Tier 1
    # (LLM judge) may fill them; otherwise Tier 2 (embedding partition) does.
    # Tier 3 (the dedicated refute_when search) then runs on TOP of whichever
    # ran — it is the ONLY channel that discovers disputes (T059), so it must
    # never be short-circuited by the confirming tier that happened to run.
    confirming_ids: list[int] = []
    refuting_ids: list[int] = []
    llm_judged = False

    # ── Tier 1: LLM judge (enhancement #1/#2) ──
    if llm_ctx is not None and llm_ctx.remaining > 0:
        try:
            candidates = await pool.fetch(
                f"""
                SELECT id, content, metadata,
                       1 - (embedding <=> $1::vector) AS similarity
                FROM nmem_long_term_memory
                WHERE created_at > $2
                  AND embedding IS NOT NULL
                  AND 1 - (embedding <=> $1::vector) > $3{excl}{_foreign_annotation_clause(4)}
                ORDER BY similarity DESC
                LIMIT 6
                """,
                json.dumps(emb), _naive(row["created_at"]),
                config.settings.hypothesis_grounding_llm_candidate_similarity,
                str(row["id"]),  # $4 is ::text (asyncpg binds by declared type)
            )
        except Exception as e:
            log.warning("  LLM-grounding candidate fetch failed: %s", e)
            candidates = []
        # Drop already-counted rows (cross-cycle dedupe) and T011 foreign
        # annotations (targeted evidence for a different hypothesis).
        candidates = [
            c for c in candidates
            if c["id"] not in seen_ids
            and not _annotation_is_foreign(c["metadata"], row["id"])
        ]
        if candidates:
            # Spend one budget unit whether or not the judge succeeds — a
            # failing model shouldn't be retried against every row in the pass.
            llm_ctx.remaining -= 1
            judged = await _llm_judge_hypothesis_evidence(
                llm_ctx,
                hypothesis=row["description"] or query_text,
                watch_for=predicate.get("watch_for") or "",
                candidates=candidates,
            )
            if judged is not None:
                # The judge's confirms/refutes partition stands for this pass;
                # Tier 2 is skipped, but Tier 3 (refute_when) still runs below.
                confirming_ids, refuting_ids = judged
                llm_judged = True
            # judged is None → LLM error; fall through to embedding-only.

    # ── Tier 2: embedding-only (default + fallback) ──
    # Only when the LLM judge did NOT classify this pass — otherwise its
    # confirms/refutes partition already stands and re-partitioning the same
    # rows by the coarse cosine gate would double-count them.
    if not llm_judged:
        matches = await pool.fetch(
            f"""
            SELECT id, content, metadata,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM nmem_long_term_memory
            WHERE created_at > $2
              AND embedding IS NOT NULL
              AND 1 - (embedding <=> $1::vector) > {sim}{excl}{_foreign_annotation_clause(3)}
            ORDER BY similarity DESC
            LIMIT 10
            """,
            # nmem_long_term_memory.created_at is naive (TIMESTAMP); this row's
            # created_at is aware (symbol_* is TIMESTAMPTZ). Strip tz so asyncpg
            # doesn't reject a naive-vs-aware comparison. (nmem's 0.9.2 bug class.)
            json.dumps(emb), _naive(row["created_at"]), str(row["id"]),
        )
        for m in matches:
            # Codex P1 dedupe — skip evidence we already counted on a
            # previous cycle. Without this, the same LTM row would
            # accumulate +1 each pass and trip the threshold falsely.
            if m["id"] in seen_ids:
                continue
            metadata = m["metadata"] or {}
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except Exception:
                    metadata = {}
            # T011: a targeted annotation for a DIFFERENT hypothesis is private
            # to that hypothesis — skip it entirely (its supports polarity must
            # not bleed onto this topically-similar one).
            if _annotation_is_foreign(metadata, row["id"]):
                continue
            if isinstance(metadata, dict) and metadata.get("supports") is False:
                # Explicit refutation tag — always counts as refuting
                # regardless of predicate polarity.
                refuting_ids.append(m["id"])
            elif polarity == "refutes":
                refuting_ids.append(m["id"])
            else:
                confirming_ids.append(m["id"])

    # ── Tier 3: search for the REFUTING observation in its own right ──
    #
    # This is what was missing, and it is why `disputed` had never once occurred
    # across 482 live hypotheses. The two-sided accumulator, the thresholds and
    # the LTD path all existed; nothing ever FED the refuting side, because the
    # search only ever looked for `watch_for`. Refuting evidence turned up only
    # when the LLM judge happened to classify a watch_for-similar row as
    # contradicting — an accident, not a test.
    #
    # `refute_when` is a different observation, so it needs its own embedding and
    # its own search. Runs after WHICHEVER confirming tier ran — Tier 1 (LLM
    # judge) and Tier 2 (embedding) both fall through to here (T059). The LLM
    # judge only ever sees candidates fetched by the `watch_for` embedding, so
    # without this a judge-confirmed belief would never have its counterexample
    # searched — the confirming tier must not silently remove the only channel
    # through which the agent can discover it was wrong.
    refute_query = (predicate.get("refute_query_hint")
                    or predicate.get("refute_when") or "")
    if refute_query:
        try:
            r_emb = embedder.embed(refute_query)
            r_matches = await pool.fetch(
                f"""
                SELECT id, metadata FROM nmem_long_term_memory
                WHERE created_at > $2
                  AND embedding IS NOT NULL
                  AND 1 - (embedding <=> $1::vector) > {sim}{excl}{_foreign_annotation_clause(3)}
                ORDER BY 1 - (embedding <=> $1::vector) DESC
                LIMIT 10
                """,
                json.dumps(r_emb), _naive(row["created_at"]), str(row["id"]),
            )
            for m in r_matches:
                # Never let one observation count on both sides: a row already
                # taken as confirming stays confirming, and the dedupe set still
                # applies across cycles.
                if (m["id"] in seen_ids or m["id"] in confirming_ids
                        or m["id"] in refuting_ids):
                    continue
                # T011 (codex): the same ownership filter as the embedding tier.
                # Without it a foreign annotation skipped above re-enters here —
                # this SELECT is the refuting side, so a targeted annotation for
                # another hypothesis would DISPUTE this one. Foreign → skip.
                if _annotation_is_foreign(m["metadata"], row["id"]):
                    continue
                refuting_ids.append(m["id"])
        except Exception as e:  # noqa: BLE001 — a failed refute search must not
            # take down the confirming result we already have
            log.debug("  refuting-evidence search failed: %s", e)

    # Cap per-pass increments so a single noisy LTM batch can't over-count. T115: the cap limits the
    # COUNT, not which rows are spent — return EVERY evaluated id (including those dropped past the cap) so
    # the caller marks them all seen. Otherwise a dropped confirming row is re-fetched next cycle and
    # re-counted, or (worse) picked up by the refute_when search below the cut and counted as REFUTING —
    # one memory inflating BOTH evidence sides across cycles. The cap is SIZED TO THE THRESHOLDS (not a
    # bare 3): since marked-seen rows are spent permanently, a smaller cap would discard genuine evidence a
    # higher threshold still needs; at cap>=threshold any pass that drops rows already crosses the bar and
    # transitions the row that pass, so the dropped excess is never needed again.
    cap = _evidence_pass_cap()
    return len(confirming_ids[:cap]), len(refuting_ids[:cap]), confirming_ids + refuting_ids


async def _check_edge_appearance(
    pool, row, predicate: dict, polarity: str, seen_ids: set[int],
) -> tuple[int, int, list[int]]:
    """Check symbol_edges for a new edge between the anchors.

    Looks up the anchor nodes by label (case-insensitive), then for
    new edges created after the hypothesis was made. polarity='confirms'
    means the appearance confirms; polarity='refutes' means appearance
    refutes (rare — would only happen for hypotheses of the form "X
    and Y will NOT be directly connected").

    T010: evidence is the count of INDEPENDENT source observations attesting
    the matched edge (distinct source LTM ids in `source_ids`), NOT the number
    of edge rows. The unique index makes an exact-type edge a single row, so
    counting edges topped out at 1 and could never reach the N=3 threshold; a
    correctly, repeatedly observed relationship stayed speculative forever.

    Codex P2 (0.6.0 final): the query also filters by the predicted
    edge_type when the predicate provides one. Without this filter,
    a hypothesis predicting "A causes B" would be confirmed by an
    unrelated `A related_to B` edge that happens to appear later.
    When no expected_edge_type is given, falls back to the full
    CAUSAL_EDGE_TYPES set — most edge_appearance predicates are about
    causal links, so causal-only is the safer default than any-edge.
    """
    anchors = predicate.get("anchors") or []
    if len(anchors) < 2:
        return 0, 0, []
    anchor_a = str(anchors[0]).strip()
    anchor_b = str(anchors[1]).strip()
    if not anchor_a or not anchor_b:
        return 0, 0, []

    expected = (predicate.get("expected_edge_type") or "").strip().lower()
    if expected:
        edge_types = [expected]
    else:
        # Fallback — restrict to causal edges as the safest default
        # when the predicate didn't specify (most edge_appearance
        # predicates target causal links).
        edge_types = list(config.CAUSAL_EDGE_TYPES)

    edges = await pool.fetch(
        """
        SELECT e.id, e.source_ids
        FROM symbol_edges e
        JOIN symbol_nodes a ON e.source_id = a.id
        JOIN symbol_nodes b ON e.target_id = b.id
        WHERE LOWER(a.label) = LOWER($1)
          AND LOWER(b.label) = LOWER($2)
          AND e.edge_type = ANY($4::text[])
          AND e.created_at > $3
          -- Only edges that are STILL HELD count as confirming a claim about
          -- now. `symbol_edges` has carried valid_from/valid_until from the
          -- start ("NULL = always true" / "NULL = still true") and the
          -- relational lane uses them, but the symbolic lane never has — so a
          -- retracted edge went on confirming a hypothesis forever. NULL means
          -- unbounded, which is the existing convention.
          AND (e.valid_from IS NULL OR e.valid_from <= NOW())
          AND (e.valid_until IS NULL OR e.valid_until > NOW())
        LIMIT 10
        """,
        anchor_a, anchor_b, row["created_at"], edge_types,
    )
    if not edges:
        return 0, 0, []
    # T010: the unique index (source_id, target_id, edge_type) means an exact
    # edge is a SINGLE row, so counting edge IDs tops out at 1 and can never
    # reach the N=3 evidence threshold — a correctly, repeatedly observed
    # relationship stayed speculative forever. Count the INDEPENDENT source
    # observations that attest the edge instead: each distinct source LTM id in
    # the edge's `source_ids` (accumulated by graph.upsert_edge on every
    # re-observation) is one independent attribution. Keying on source id (not
    # edge id) also lets a later, genuinely-new observation add evidence while
    # the cross-cycle dedupe (seen_ids) still blocks double-counting.
    # Partition PER EDGE (the query can return a mix when expected_edge_type is
    # omitted). Attribution PRESENCE (any source ref, any tier) is detected
    # before filtering to usable ltm ids — an edge carrying non-ltm attribution
    # (e.g. tier 'stm') is attributed-but-non-qualifying, NOT a bare appearance.
    src_ids: set[int] = set()
    any_bare = False
    for e in edges:
        refs = _parse_source_ids(e["source_ids"])
        if not refs:
            any_bare = True
            continue
        for ref in refs:
            if isinstance(ref, dict):
                sid = ref.get("id")
                if isinstance(sid, int) and ref.get("tier", "ltm") == "ltm":
                    src_ids.add(sid)

    # Attributed edges → count INDEPENDENT source observations: distinct source
    # LTM ids, minus already-counted, recorded AFTER the hypothesis (grounding-
    # contract cutoff) and not self-authored (T009). This is what lets a
    # repeatedly-observed edge accumulate toward the threshold.
    fresh = src_ids - seen_ids
    if fresh:
        fresh = await _independent_source_ids(
            pool, fresh, _naive(row["created_at"]))
    ids = sorted(fresh)

    # Bare edges (no attribution at all — ~59% of the live graph) → their
    # APPEARANCE is one confirmation this pass (the edge query already enforced
    # the predicted type, post-hypothesis recency, and still-held/valid_until).
    # Bounded to ONE regardless of how many bare edges match, and recording NO
    # evidence id — edge ids must never enter the LTM-id evidence_ids namespace
    # (migration 037 removed exactly that mixing; a numeric collision would drop
    # a real LTM source or mis-join in self_confirmation_stats). With no id to
    # dedupe on, the appearance contributes one per grounding sweep, so a bare
    # edge grounds only after the threshold's worth of sweeps re-confirm it
    # holds — never from a single pass, never gameable by one old edge.
    bare_conf = 1 if any_bare else 0

    total = len(ids) + bare_conf
    if total == 0:
        return 0, 0, []
    # evidence_ids carries ONLY the qualifying LTM source ids (never edge ids).
    if polarity == "refutes":
        return 0, total, ids
    return total, 0, ids


async def _check_via_fuzzy_fallback(
    pool, embedder, row, sim: float, seen_ids: set[int],
) -> tuple[int, int, list[int]]:
    """Pre-0.6.0 path. Embed the description, find LTM matches.

    Only counts confirming evidence — refutation requires the
    structured predicate. The 0.5.4 metadata.supports=false filter
    is still applied as a hard refutation signal.
    """
    description = row["description"] or ""
    if not description:
        return 0, 0, []
    emb = embedder.embed(description)
    # T009: the fuzzy fallback matches on the hypothesis's OWN description, so
    # its own journal→LTM restatement is the highest-similarity "confirmation".
    # Excluding self-authored rows here is the most important of the four fetches.
    excl = _self_authored_clause()

    matches = await pool.fetch(
        f"""
        SELECT id, metadata
        FROM nmem_long_term_memory
        WHERE created_at > $1
          AND embedding IS NOT NULL
          AND 1 - (embedding <=> $2::vector) > {sim}
          AND NOT (
              metadata IS NOT NULL
              AND metadata @> '{{"supports": false}}'::jsonb
          ){excl}{_foreign_annotation_clause(3)}
        ORDER BY 1 - (embedding <=> $2::vector) DESC
        LIMIT 3
        """,
        # Strip tz: naive LTM.created_at vs aware symbol_* created_at (see above).
        _naive(row["created_at"]), json.dumps(emb), str(row["id"]),
    )
    if not matches:
        return 0, 0, []
    # Codex P1 dedupe — exclude already-counted matches.
    ids = [m["id"] for m in matches if m["id"] not in seen_ids]
    if not ids:
        return 0, 0, []
    return len(ids), 0, ids


async def _apply_plasticity(pool, row, *, apply_ltd: bool) -> int:
    """Apply LTP (confirmation) or LTD (refutation) to the path edges.

    Returns the number of edges affected. Errors swallowed defensively.
    """
    raw_edges = row.get("path_edges") if hasattr(row, "get") else row["path_edges"]
    path_edges = (
        raw_edges if isinstance(raw_edges, list)
        else json.loads(raw_edges) if raw_edges
        else []
    )
    if not path_edges:
        return 0
    try:
        if apply_ltd:
            from nmem_sym.plasticity import apply_ltd as _apply
            # A refuted hypothesis FALSIFIED its path → contradiction (recovery-eligible), not disuse. (T120)
            await _apply(pool, path_edges, cause="contradiction")
            return len(path_edges)
        from nmem_sym.plasticity import apply_ltp as _apply
        await _apply(pool, path_edges)
    except Exception as e:
        log.warning("plasticity application failed: %s", e)
        return 0
    return len(path_edges)


async def _emit_hypothesis_event(
    emitter, event_name: str, row, evidence_ids: list[int],
) -> None:
    """Fire hypothesis.confirmed or hypothesis.disputed via the bridge
    drive emitter. No-op when emitter is None (standalone path)."""
    if emitter is None:
        return
    try:
        await emitter(event_name, {
            "hypothesis_id": row["id"],
            "hypothesis_type": row.get("hypothesis_type", "path_bridge")
                if hasattr(row, "get") else row["hypothesis_type"],
            "evidence_ids": evidence_ids,
        })
    except Exception:
        log.debug("hypothesis event emission failed for #%d", row["id"],
                  exc_info=True)


# ── Phase 0: honest belief-revision instrumentation ─────────
#
# Every metric below answers one question: "is this loop actually learning, or
# is it agreeing with itself?" Three properties are load-bearing, and each one
# is a correction to how the pre-Phase-0 metrics worked:
#
#   1. AGENT-AGNOSTIC. nmem is not tied to any one agent. Nothing here may assume a domain,
#      an edge vocabulary, or that the deployment has a self-model at all. The
#      edge vocabulary is read from the live graph; self-confirmation is
#      resolved through a structural FK-shaped join, never a content prefix
#      (a prefix like "[hypothesis]" is a host formatting choice, not a fact
#      about the stack).
#   2. RETENTION-NEUTRAL where it matters. Rates over the live table are biased
#      by status-asymmetric TTLs; the verdict ledger exists to escape that.
#   3. HONEST ABOUT NOT KNOWING. A rate over an empty or tiny denominator is
#      None, not 0.0 and not 1.0. The pre-Phase-0 hit_rate_v06 returned 1.000
#      from 20 grounded and 0 disputed, which read as "perfect" when the truth
#      was "this loop has never once changed its mind".
#
# COST. These run on the self-model snapshot path (dreamstate cadence, not
# per-tick), and the snapshot is what the appraiser reads — so they must not
# grow without bound as a deployment accumulates history. Each diagnostic query
# is therefore bounded by hypothesis_metrics_window_days, making cost track
# RECENT activity rather than lifetime volume. Measured unbounded on a
# reference deployment (1,716 hypotheses / 1,648 nodes / 520 LTM rows): 1.3ms for the
# self-confirmation join and 3.3ms for the endpoint double-join.


async def live_edge_vocabulary(pool: asyncpg.Pool) -> set[str] | None:
    """Edge types this deployment actually has, read from the graph.

    Deliberately NOT config.DEFAULT_EDGE_TYPES: a deployment may extend the
    vocabulary with domain edge types, and a hypothesis predicting one of
    those is perfectly legitimate. The question this answers is only ever
    "could the watcher EVER see this edge type here?".
    """
    try:
        # NB unwindowed BY DESIGN: the question is "could this edge type ever
        # appear here", so restricting to recent edges would wrongly brand a
        # predicate for a long-established type as unfalsifiable.
        #
        # idx_symbol_edges_edge_type (migration 033) exists to give the planner
        # a cheaper option at scale. It does NOT make this free, and measurement
        # says the planner ignores it at small sizes: in a reference deployment (8,381
        # edges, 56 distinct types) it still picks Seq Scan + HashAggregate at
        # 0.99ms, which is the right call. Postgres has no loose/skip index
        # scan, so the win at scale is a narrow index-only scan instead of a
        # wide heap scan — a constant-factor improvement, not a change in
        # complexity. This remains O(edges) and runs on the snapshot path.
        rows = await pool.fetch("SELECT DISTINCT edge_type FROM symbol_edges")
        # Row ACCESS is inside the guard too: a caller-supplied pool (or a
        # schema drift) can hand back rows without the column, and a metric
        # must never raise into the stats caller.
        # RAW, deliberately. This set is compared against a lowercased
        # predicate because that is exactly what the watcher does:
        # _check_edge_appearance binds `expected.strip().lower()` and matches
        # `e.edge_type = ANY(...)` case-SENSITIVELY. So a 'Causes' edge really
        # is unreachable for a 'causes' predicate, and lowercasing here (the
        # earlier cut) scored that unmatchable predicate as falsifiable —
        # understating unfalsifiability, the flattering direction. Mirror the
        # watcher rather than being independently reasonable.
        return {r["edge_type"] for r in rows if r["edge_type"]}
    except Exception as e:  # noqa: BLE001 — a metric must never break a caller
        # None, not an empty set: "the graph has no edges" and "I could not
        # ask" are different facts, and only the caller can decide what to do
        # with each. Every other Phase 0 surface makes this distinction.
        log.debug("live_edge_vocabulary failed: %s", e)
        return None


async def unfalsifiable_predicate_rate(
    pool: asyncpg.Pool,
) -> tuple[float | None, int | None, int | None, bool]:
    """Share of edge_appearance predicates naming an edge type that cannot occur.

    An `edge_appearance` predicate whose `expected_edge_type` is outside the
    live vocabulary can never be confirmed (the watcher queries for that exact
    type) and — because absence is not yet counted as refutation — can never be
    refuted either. Such a hypothesis is write-only: it costs an LLM call,
    occupies the recall channel, and returns nothing to the model.

    Returns (rate, unmatchable, total). rate is None when no such predicate
    exists, or when the graph has no edges to form a vocabulary from — in both
    cases the question is unanswerable rather than zero.
    """
    vocab = await live_edge_vocabulary(pool)
    if vocab is None:
        return None, None, None, True      # could not ask
    if not vocab:
        return None, None, None, False     # asked; the graph has no edges
    try:
        rows = await pool.fetch(
            # Scope to the ONLY kind whose expected_edge_type a watcher reads.
            # An ltm_observation or prediction_outcome predicate may carry the
            # key (the LLM is not prevented from emitting it) but nothing ever
            # queries on it, so counting those as "unfalsifiable because the
            # edge type is absent" attributes a failure to the wrong cause and
            # inflates the rate.
            "SELECT test_predicate->>'expected_edge_type' AS et "
            "FROM symbol_hypotheses "
            "WHERE test_predicate->>'kind' = 'edge_appearance' "
            "  AND test_predicate ? 'expected_edge_type' "
            "  AND created_at > NOW() - make_interval(days => $1)",
            config.settings.hypothesis_metrics_window_days,
        )
        total = len(rows)
        if not total:
            return None, 0, 0, False
        # An ABSENT/empty expected_edge_type is matchable: _check_edge_appearance
        # falls back to CAUSAL_EDGE_TYPES when the predicate omits it, so
        # counting it unmatchable inflated this rate. Only a type that is
        # PRESENT and outside the vocabulary is genuinely unreachable.
        # Mirror _check_edge_appearance EXACTLY: it lowercases the predicate and
        # matches `e.edge_type = ANY(...)` case-sensitively against raw
        # edge_type. So the test is "lowercased predicate present in the RAW
        # vocabulary" — '  CAUSES ' matches a 'causes' edge (the watcher would
        # find it), while 'metabolises_to' does NOT match a 'Metabolises_To'
        # edge (the watcher would not). Adding a case-insensitive fallback here
        # undoes that mirroring and understates unfalsifiability.
        bad = 0
        for r in rows:
            et = (r["et"] or "").strip()
            if et and et.lower() not in vocab:
                bad += 1
        return round(bad / total, 3), bad, total, False
    except Exception as e:  # noqa: BLE001
        log.debug("unfalsifiable_predicate_rate failed: %s", e)
        return None, None, None, True


async def self_confirmation_stats(pool: asyncpg.Pool) -> dict:
    """How much grounding evidence is the agent's own prior output?

    Resolved structurally: an evidence LTM row carries `source_journal_id`;
    every hypothesis carries the `journal_entry_id` of the journal entry its
    dual-write created. If an evidence row's source journal is ANY hypothesis's
    journal entry, that evidence is the hypothesis subsystem quoting itself.
    If it is THIS hypothesis's own journal entry, the hypothesis literally
    confirmed itself.

    This is the Phase-1 acceptance metric. Baseline measured in a reference
    deployment 2026-09-20: 536/579 evidence rows (0.926) self-derived, 44 literally own.

    Returns zeros with rate=None when the deployment has no linkage columns
    (older nmem) — absence of the join is not evidence of purity.
    """
    # `unavailable` starts TRUE, cleared only on a successful read. Without it
    # a detached nmem or a malformed row is indistinguishable from "this graph
    # has no self-confirmation" — and since this is the Phase-1 ACCEPTANCE
    # metric, that failure mode reads as a pass.
    out = {
        "evidence_rows": 0,
        "unjoined_evidence": 0,
        "self_derived": 0,
        "own_journal": 0,
        "self_confirmed_rate": None,
        "affected_hypotheses": 0,
        "unavailable": True,
    }
    try:
        row = await pool.fetchrow(
            """
            WITH ev AS (
                SELECT h.id AS hyp_id,
                       h.journal_entry_id AS own_journal,
                       (jsonb_array_elements_text(e.v))::bigint AS ltm_id
                FROM symbol_hypotheses h
                CROSS JOIN LATERAL (
                    -- Keep only NUMBER elements. ::bigint raises on anything
                    -- else, which would take this metric — the Phase-1
                    -- ACCEPTANCE metric, where a permanent `unavailable`
                    -- reads as a PASS — dark for the whole deployment. The
                    -- sibling surfaces already guard elements; this was the
                    -- one place the symmetry was not applied.
                    SELECT COALESCE(jsonb_agg(el), '[]'::jsonb) AS v
                    FROM jsonb_array_elements(h.evidence_ids) el
                    WHERE (el #>> '{}') ~ '^-?[0-9]+$'
                ) e
                WHERE h.status = 'grounded'
                  -- T060: a prediction_outcome hypothesis's evidence_ids hold symbol_predictions
                  -- ids, NOT nmem_long_term_memory ids (an independent id space). Joining them to
                  -- LTM below would spuriously match unrelated rows and pollute this acceptance
                  -- metric, so exclude that kind — it has no LTM-backed evidence to attribute.
                  AND h.test_predicate->>'kind' IS DISTINCT FROM 'prediction_outcome'
                  -- MUST be a CASE, not `jsonb_typeof(x)='array' AND
                  -- jsonb_array_length(x) > 0`.
                  --
                  -- Postgres does NOT guarantee short-circuit AND in a WHERE
                  -- clause: it may evaluate both quals in either order, and
                  -- empirically it does. So the guarded-looking form still
                  -- raises "cannot get array length of a non-array" on the
                  -- first malformed row and takes this metric — the Phase-1
                  -- ACCEPTANCE metric — permanently dark at debug level. That
                  -- ordering IS safe inside a CASE (which is lazy by
                  -- definition), which is why record_verdicts_bulk was fine
                  -- and this was not. Three review rounds read this as correct.
                  AND CASE WHEN jsonb_typeof(h.evidence_ids) = 'array'
                           THEN jsonb_array_length(h.evidence_ids) ELSE 0 END > 0
                  AND h.created_at > NOW() - make_interval(days => $1)
            ),
            j AS (
                SELECT DISTINCT journal_entry_id AS jid
                FROM symbol_hypotheses WHERE journal_entry_id IS NOT NULL
            )
            SELECT
                COUNT(*)                                          AS evidence_rows,
                -- Evidence ids that did NOT join to an LTM row (pruned or
                -- cross-database). The inner join drops them silently, so the
                -- denominator shrinks without saying so; surfacing the gap
                -- keeps the rate interpretable.
                (SELECT COUNT(*) FROM ev) - COUNT(*)              AS unjoined_evidence,
                COUNT(*) FILTER (WHERE l.source_journal_id IN (SELECT jid FROM j))
                                                                  AS self_derived,
                COUNT(*) FILTER (WHERE l.source_journal_id IS NOT NULL
                                   AND l.source_journal_id = ev.own_journal)
                                                                  AS own_journal,
                COUNT(DISTINCT ev.hyp_id) FILTER (
                    WHERE l.source_journal_id IN (SELECT jid FROM j))
                                                                  AS affected_hypotheses
            FROM ev
            JOIN nmem_long_term_memory l ON l.id = ev.ltm_id
            """,
            config.settings.hypothesis_metrics_window_days,
        )
        if not row:
            return out
        # Read every field BEFORE clearing `unavailable`. Clearing it first
        # (the earlier cut) meant a row that came back with an unexpected
        # shape — a KeyError below — returned unavailable=False, asserting the
        # metric was fine when the read had in fact failed halfway. Caught by
        # test_unexpected_row_shape_never_raises.
        unjoined = max(row["unjoined_evidence"] or 0, 0)
        evidence_rows = row["evidence_rows"]
        if evidence_rows:
            self_derived = row["self_derived"]
            own_journal = row["own_journal"]
            affected = row["affected_hypotheses"]

        out["unavailable"] = False
        # unjoined_evidence may be non-zero even with no joined evidence, and
        # is exactly what explains an empty result — an earlier cut returned
        # before publishing it.
        out["unjoined_evidence"] = unjoined
        if not evidence_rows:
            return out
        out.update(
            evidence_rows=evidence_rows,
            self_derived=self_derived,
            own_journal=own_journal,
            affected_hypotheses=affected,
            self_confirmed_rate=round(self_derived / evidence_rows, 3),
        )
        return out
    except Exception as e:  # noqa: BLE001 — nmem may not be co-located
        log.debug("self_confirmation_stats unavailable: %s", e)
        return out


async def self_model_endpoint_rate(pool: asyncpg.Pool) -> tuple[float | None, int, int, int | None]:
    """Share of hypotheses whose CLAIM endpoints are the agent's own self-model.

    Classified on `node_type` prefix `self` only. That is exact and portable:
    a deployment with no self-model scores 0.0 and is unaffected by this
    metric entirely.

    It is deliberately an UNDERCOUNT of process contamination. Process
    telemetry extracted into an ordinary `concept` node — "changing the
    approach/actuator", "verbatim quotes" — is indistinguishable from domain
    content without write-time provenance, which does not exist yet (Phase 5,
    decision D2). Measured in a reference deployment 2026-09-20: this metric says 0.603,
    while a label-pattern probe put true process contamination near 0.82. Do
    not present this number as "share of process hypotheses"; it is a floor.
    """
    try:
        row = await pool.fetchrow(
            """
            WITH scoped AS (
                SELECT h.id, h.path_nodes
                FROM symbol_hypotheses h
                WHERE h.created_at > NOW() - make_interval(days => $1)
            ),
            usable AS (
                -- One CASE decides usability, for the same reason as above:
                -- WHERE-clause AND does not short-circuit, so a `jsonb_typeof`
                -- qual cannot protect a later `jsonb_array_length` or a
                -- `::bigint` cast. Nesting the checks makes the laziness
                -- explicit and guaranteed.
                SELECT h.id, h.path_nodes
                FROM scoped h
                WHERE CASE
                        WHEN h.path_nodes IS NULL THEN FALSE
                        WHEN jsonb_typeof(h.path_nodes) <> 'array' THEN FALSE
                        WHEN jsonb_array_length(h.path_nodes) < 1 THEN FALSE
                        -- Endpoints must be numbers or the cast below raises.
                        -- Same predicate the ledger CASE uses, so the two
                        -- surfaces agree on which rows are classifiable.
                        WHEN (h.path_nodes->>0) IS NULL THEN FALSE
                        WHEN (h.path_nodes->>(
                                 jsonb_array_length(h.path_nodes)-1)) IS NULL
                             THEN FALSE
                        WHEN (h.path_nodes->>0) !~ '^-?[0-9]+$' THEN FALSE
                        WHEN (h.path_nodes->>(
                                 jsonb_array_length(h.path_nodes)-1)) !~ '^-?[0-9]+$'
                             THEN FALSE
                        ELSE TRUE
                      END
            ),
            ep AS (
                SELECT u.id,
                       (u.path_nodes->>0)::bigint AS a,
                       (u.path_nodes->>(jsonb_array_length(u.path_nodes)-1))::bigint AS b
                FROM usable u
            )
            SELECT
                -- Denominator counts only rows whose BOTH endpoints resolve.
                -- An unresolvable endpoint used to land in the denominator as
                -- "not self-model", diverging from the ledger (which records
                -- endpoint_class=NULL for the same row) and biasing the rate
                -- DOWN — understating self-model contamination again.
                COUNT(*) FILTER (WHERE na.id IS NOT NULL AND nb.id IS NOT NULL)
                    AS total,
                -- The numerator MUST carry the same resolve guard as the
                -- denominator. Round 6 narrowed the denominator and left this
                -- unguarded, so a row with a self_* first endpoint and an
                -- unresolvable second counted in self_ep but not in total —
                -- producing a rate above 1.0 (measured 2.0, count 2 of
                -- total 1). An impossible number on a surface whose entire
                -- purpose is being trustworthy.
                COUNT(*) FILTER (WHERE na.id IS NOT NULL AND nb.id IS NOT NULL
                                   AND (na.node_type LIKE 'self%'
                                     OR nb.node_type LIKE 'self%')) AS self_ep,
                COUNT(*) FILTER (WHERE na.id IS NULL OR nb.id IS NULL)
                    AS unresolvable,
                -- Rows the usable-CASE excluded (malformed/empty path_nodes).
                -- Without this they appeared in neither total nor
                -- unresolvable and simply vanished from the accounting.
                (SELECT COUNT(*) FROM scoped) - (SELECT COUNT(*) FROM ep)
                    AS unclassifiable
            FROM ep
            LEFT JOIN symbol_nodes na ON na.id = ep.a
            LEFT JOIN symbol_nodes nb ON nb.id = ep.b
            """,
            config.settings.hypothesis_metrics_window_days,
        )
        if not row:
            return None, None, None, None
        unresolvable = (row["unresolvable"] or 0) + (row["unclassifiable"] or 0)
        if not row["total"]:
            # Read succeeded, nothing classifiable. 0 counts are real here.
            return None, 0, 0, unresolvable
        return (round(row["self_ep"] / row["total"], 3),
                row["self_ep"], row["total"], unresolvable)
    except Exception as e:  # noqa: BLE001
        log.debug("self_model_endpoint_rate failed: %s", e)
        # None for the counts too: an outage must not read as "0 self-model
        # endpoints out of 0 hypotheses".
        return None, None, None, None


TERMINAL_VERDICTS: frozenset[str] = frozenset({
    "grounded", "disputed", "superseded", "unfalsified",
})


async def record_verdict(pool: asyncpg.Pool, hypothesis_id: int, verdict: str) -> bool:
    """Append one terminal verdict to the retention-neutral ledger.

    Reads the hypothesis's COMMITTED state rather than accepting a caller-
    supplied row. The first cut took the pre-UPDATE row the grounding loop
    already had in hand, which recorded `evidence_confirming=0` for any
    hypothesis that accumulated its evidence and grounded within a single
    cycle — the ledger disagreed with the table it was summarising.

    WRITE-ONLY observability: nothing reads this table to make a decision, so a
    failure must never propagate. A lost metric beats a broken transition.
    """
    return await record_verdicts_bulk(pool, [hypothesis_id], verdict) > 0


async def record_verdicts_bulk(
    pool: asyncpg.Pool, hypothesis_ids, verdict: str,
) -> int:
    """Ledger many hypotheses under one verdict in a single statement.

    Supersession marks an arbitrary number of competitors at once; doing that
    as one record_verdict() per row would be an N+1 against a table nothing
    reads for cognition. The endpoint classification is folded into the same
    INSERT ... SELECT so no extra round-trip is needed for it either.

    Write-only observability: returns 0 and logs at debug on any failure.
    """
    try:
        # Coercion INSIDE the guard: a malformed competes_with element (the list
        # is caller-supplied JSONB) would otherwise let observability raise into
        # supersede_competitors, stripping the protection its own UPDATE has.
        ids = [int(h) for h in (hypothesis_ids or [])]
        if not ids:
            return 0
        result = await pool.execute(
            """
            INSERT INTO symbol_hypothesis_verdicts
                (hypothesis_id, hypothesis_type, verdict, surprise_level,
                 evidence_confirming, evidence_refuting, endpoint_class)
            SELECT h.id,
                   COALESCE(h.hypothesis_type, 'path_bridge'),
                   $2,
                   h.surprise_level,
                   COALESCE(h.evidence_confirming, 0),
                   COALESCE(h.evidence_refuting, 0),
                   CASE
                       -- jsonb_array_length(NULL) is NULL, and `NULL < 1` is
                       -- NULL, not TRUE — so a bare `< 1` test would fall
                       -- through to ELSE and silently record an unclassifiable
                       -- hypothesis as 'domain'. That is precisely the fold-in
                       -- this classification must never make.
                       WHEN h.path_nodes IS NULL THEN NULL
                       WHEN jsonb_typeof(h.path_nodes) <> 'array' THEN NULL
                       WHEN jsonb_array_length(h.path_nodes) < 1 THEN NULL
                       -- Both endpoints must resolve to a live node. If either
                       -- is missing we cannot rule out a self_* endpoint, so
                       -- the honest answer is "unknown", not 'domain'.
                       -- Endpoints must be NUMBERS, checked before any cast.
                       --
                       -- Two defects collapse into this one predicate. A JSON
                       -- null endpoint casts to SQL NULL and COUNT(DISTINCT)
                       -- ignores NULLs on BOTH sides, so [null,7] counted
                       -- 1 = 1 and recorded 'domain' — the fold-in this
                       -- column's contract forbids, in the flattering
                       -- direction. And a non-numeric element such as
                       -- ["a","b"] makes ::bigint raise "invalid input syntax
                       -- for type bigint", which aborts the ENTIRE batch:
                       -- verified 3 ids in, 0 ledger rows out. Since the
                       -- ledger is append-only with no retry, those verdicts
                       -- would be lost permanently.
                       -- NULL endpoints rejected EXPLICITLY, before the regex.
                       -- `NULL !~ '…'` evaluates to NULL, not TRUE, so a JSON
                       -- null would NOT trip the regex branch — and the resolve
                       -- check below cannot catch it either, because
                       -- COUNT(DISTINCT) ignores NULLs on both sides and the
                       -- counts match. Relying on the regex alone silently
                       -- restored '[null,2]' -> 'domain', the fold-in this
                       -- column forbids. Caught by the batch-resilience test.
                       WHEN (h.path_nodes->>0) IS NULL
                         OR (h.path_nodes->>(
                                jsonb_array_length(h.path_nodes)-1)) IS NULL
                           THEN NULL
                       -- INTEGER text, not merely jsonb 'number': ::bigint
                       -- still raises on 1.5.
                       WHEN (h.path_nodes->>0) !~ '^-?[0-9]+$'
                         OR (h.path_nodes->>(
                                jsonb_array_length(h.path_nodes)-1)) !~ '^-?[0-9]+$'
                           THEN NULL
                       WHEN (
                           SELECT COUNT(DISTINCT n.id) FROM symbol_nodes n
                           WHERE n.id IN (
                               (h.path_nodes->>0)::bigint,
                               (h.path_nodes->>(jsonb_array_length(h.path_nodes)-1))::bigint)
                       ) < (
                           SELECT COUNT(DISTINCT x) FROM (VALUES
                               ((h.path_nodes->>0)::bigint),
                               ((h.path_nodes->>(jsonb_array_length(h.path_nodes)-1))::bigint)
                           ) v(x)
                       ) THEN NULL
                       WHEN EXISTS (
                           SELECT 1 FROM symbol_nodes n
                           WHERE n.node_type LIKE 'self%'
                             AND n.id IN (
                                 (h.path_nodes->>0)::bigint,
                                 (h.path_nodes->>(jsonb_array_length(h.path_nodes)-1))::bigint
                             )
                       ) THEN 'self_model'
                       ELSE 'domain'
                   END
            FROM symbol_hypotheses h
            WHERE h.id = ANY($1::bigint[])
              -- Only ledger rows that ACTUALLY hold this verdict now. The
              -- caller may pass a candidate list (e.g. every competes_with id)
              -- while the preceding UPDATE only moved a subset — supersession
              -- skips already-grounded competitors. Reading the committed
              -- status instead of trusting the caller's list keeps the ledger
              -- from inventing verdicts that never happened.
              AND h.status = $2
            ON CONFLICT (hypothesis_id, verdict) DO NOTHING
            """,
            ids, verdict,
        )
        # Rows actually written, not ids offered. The status filter and ON
        # CONFLICT both legitimately write nothing, and a caller that reports
        # success for a no-op write is the same class of dishonesty as a
        # fabricated rate.
        try:
            return int(str(result).split()[-1])
        except (ValueError, AttributeError, IndexError):
            return 0
    except Exception as e:  # noqa: BLE001 — observability must not break cognition
        log.debug("record_verdicts_bulk(%s) failed: %s", verdict, e)
        return 0


async def learning_yield_rate(
    pool: asyncpg.Pool,
    *,
    window_hours: int = 48,
    hypothesis_types: "list[str] | None" = None,
    seed_query_prefix: str | None = None,
) -> int | None:
    """Gradable terminal verdicts in the last `window_hours` — a LAGGING value signal.

    This is what hypothesis generation should be budgeted on. The count of rows an
    op emitted says only that it ran; the count of verdicts its output has since
    reached says the pipeline produces work the system can actually resolve.

    A FIXED lookback, deliberately NOT "since this op last ran". Anchoring on the
    last run couples the measurement to the run FREQUENCY, and that coupling is
    what defeated three earlier attempts:

      * dreams are event-driven in production — `bridge._do_dreamstate` calls
        `graph.dreamstate_once()`, and one of its four triggers is evaluated every
        few seconds on node growth — so consecutive runs can be minutes apart.
        `run_session`'s multi-cycle loop is not used in production at all.
      * a hypothesis cannot be grounded until it is
        `hypothesis_grounding_min_age_hours` (24h) old, so any run-anchored window
        shorter than that is STRUCTURALLY empty and reads as "learned nothing".
      * guarding against that by refusing to measure short windows then made the
        op never throttle, because every run re-anchored the window.

    A fixed window has none of those properties: it is always measurable, running
    more often does not shrink it, and it answers the question the floor actually
    asks — "is this producer resolving anything lately?". Consecutive runs inside
    one window measure overlapping verdicts, which is correct: the EWMA then
    settles on a RATE (verdicts per window) rather than accumulating.

    `hypothesis_types` narrows by SHAPE and `seed_query_prefix` by PRODUCER. Shape
    alone is not enough: `api.hypothesize()` (the MCP tool, default shapes
    path_bridge+abductive, store=True) and `bridge.hypothesize_for_query` also
    write `path_bridge` rows with non-`low` surprise, so a shape-only filter would
    credit host- and query-driven verdicts to the dreamstate op and hold it above
    the floor while its own output resolved nothing.

    Counts `grounded` and `disputed` only:
      * `superseded` — losing to a better-evidenced rival is belief arbitration,
        not proof the row earned its cycles, and counting it would let a burst of
        near-duplicates inflate the score (volume rewarding volume again).
      * `unfalsified` (Phase 3, D4) — a hypothesis that ran out of time without
        ever being checkable is the ABSENCE of learning; paying the generator for
        unresolvable work is the incentive this removes. Inert until Phase 3.

    THE LIMIT THAT MATTERS MOST: a SELF-CONFIRMED grounding counts. In a reference deployment
    93% of grounding evidence is the agent's own prior hypotheses (Phase 0's
    `self_confirmed_rate` 0.963 -> 0.930), so this signal currently pays the
    generator for the very pathology F25 was raised against — it is a better
    proxy than a stored-row count, but it is not yet a clean one. The ledger's
    `self_confirmed` column is RESERVED and unwritten (a write-time
    implementation was reverted for making the ledger write depend on a
    co-located nmem), so it cannot be filtered here yet.

    This resolves ITSELF when Phase 1 stops self-confirmed evidence grounding
    anything: the same query then counts only externally-supported verdicts. Read
    that as a sequencing fact rather than a caveat — the budget signal becomes
    trustworthy as a by-product of the learning fix, and there is no point tuning
    the floor against it before then.

    KNOWN BIAS: the producer filter joins back to `symbol_hypotheses`, and
    `run_retention` keys on the hypothesis's `created_at` (not verdict time),
    pruning disputed rows at 14d. A refutation of an older hypothesis can lose its
    row before this join sees it, and the loss falls on REFUTATIONS — the scarcest
    outcome. It only ever UNDERSTATES yield, so it errs toward running the op. The
    real fix is a producer marker carried INTO the ledger at write time: a schema
    change, deferred deliberately.

    Returns None only when the ledger cannot be read, so the caller records
    ran-but-unmeasured rather than reading a failure as "produced nothing".
    """
    try:
        return await pool.fetchval(
            """
            SELECT COUNT(*)
            FROM symbol_hypothesis_verdicts v
            WHERE v.decided_at > NOW() - make_interval(hours => $1)
              AND v.verdict IN ('grounded', 'disputed')
              AND v.surprise_level IS DISTINCT FROM 'low'
              AND ($2::text[] IS NULL OR v.hypothesis_type = ANY($2::text[]))
              -- Producer, not just shape. NULL prefix = any producer.
              AND ($3::text IS NULL OR EXISTS (
                      SELECT 1 FROM symbol_hypotheses h
                      WHERE h.id = v.hypothesis_id
                        AND h.seed_query LIKE $3::text || '%'))
            """,
            int(window_hours), hypothesis_types, seed_query_prefix,
        )
    except Exception as e:  # noqa: BLE001 — budgeting must never break a cycle
        log.debug("learning_yield_rate failed: %s", e)
        return None


async def ledger_rates(pool: asyncpg.Pool, window_days: int | None = None) -> dict:
    """Retention-neutral belief-revision rates from the verdict ledger.

    Computed over the GRADABLE subset (surprise_level IS DISTINCT FROM 'low'),
    the same population as hit_rate_v06, so the two surfaces are directly
    comparable. `ledger_rows` remains the whole-row count and
    `ledger_nongradable` is what the filter removed, so the numbers reconcile.

    The live table cannot answer these honestly: run_retention prunes disputed
    at 14d and grounded at 90d, so any grounded/(grounded+disputed) ratio over
    it drifts toward 1.0 purely as a function of uptime.

    Rates are None below hypothesis_min_resolved_sample terminal verdicts.
    """
    window = (window_days if window_days is not None
              else config.settings.hypothesis_metrics_window_days)
    # D4 LANDED (design §17): `ledger_unfalsified` now has a producer —
    # bridge._retire_unfalsifiable archives a speculation that has failed to
    # ground `uncertainty_giveup_attempts` times and ledgers the verdict. A 0
    # here therefore means "nothing went unfalsified" again, and the field is
    # safe to alert on. It reads 0 on a deployment that leaves the knob at its
    # default 0 (never give up), which `ledger_unfalsified_implemented` cannot
    # distinguish — check the config, not just the flag, before concluding.
    # `ledger_unavailable` starts TRUE and is cleared only on a successful
    # read. Without it the fail-open's hard zeros are indistinguishable from a
    # genuinely empty ledger — which is exactly how a syntax error in this
    # query (shipped in round 3, caught in round 4) stayed silent: the surface
    # the docs tell operators to PREFER reported 0/None forever and looked
    # merely new. Mirrors the stats_unavailable flag collect_stats adopted.
    out = {
        "ledger_grounded": 0, "ledger_disputed": 0, "ledger_unfalsified": 0,
        "ledger_superseded": 0, "ledger_resolved": 0,
        "ledger_hit_rate": None, "ledger_refutation_rate": None,
        "ledger_window_days": window,
        # D4 LANDED (design §17): the terminal `unfalsified` status now has a producer
        # (bridge._retire_unfalsifiable, gated by uncertainty_giveup_attempts), so a 0 in
        # `ledger_unfalsified` once again means "nothing went unfalsified" rather than "not
        # implemented". The flag stays in the payload because consumers read it to decide whether
        # the count is interpretable; it is now True.
        "ledger_unfalsified_implemented": True,
        "ledger_rows": 0, "ledger_nongradable": 0, "ledger_reversals": 0,
        "ledger_unavailable": True,
    }
    try:
        row = await pool.fetchrow(
            """
            -- One row per HYPOTHESIS, not per ledger row.
            --
            -- The ledger is append-only and keyed (hypothesis_id, verdict), so a
            -- REVERSAL leaves both rows: bridge's reconcile path really does
            -- move a hypothesis disputed -> superseded. Counting rows would add
            -- it to the denominator twice and pull ledger_hit_rate upward —
            -- the bias this ledger exists to remove.
            --
            -- Collapse by PRECEDENCE, not recency. Recency looks natural and is
            -- wrong here: disputed -> superseded would erase the disputed row,
            -- pulling hit_rate UP and refutation_rate DOWN — the same flattering
            -- direction, reintroduced by the fix for it. What a belief-revision
            -- rate is asking is "did this loop ever demonstrate it can be
            -- wrong?", and a later supersession does not undo that it was
            -- refuted. Order by informativeness about revision:
            --
            --   disputed    (1) the loop revised a belief against itself
            --   grounded    (2) it committed to one
            --   unfalsified (3) it ran out of time without either
            --   superseded  (4) a rival won; says least about THIS hypothesis
            WITH latest AS (
                SELECT DISTINCT ON (hypothesis_id) hypothesis_id, verdict
                FROM symbol_hypothesis_verdicts
                WHERE decided_at > NOW() - make_interval(days => $1)
                  -- GRADABLE subset only, matching hit_rate_v06's denominator.
                  --
                  -- These rates previously filtered nothing while hit_rate_v06
                  -- excluded surprise_level='low' (hole-bridge rows are
                  -- structural pointers, not testable claims). Same-named
                  -- quantity over two different populations: observed live on
                  -- 2026-09-21 as ledger_hit_rate 0.958 vs hit_rate_v06 0.857,
                  -- with no way for an operator to reconcile them. That is the
                  -- duplicate-metric class this whole slice set out to remove,
                  -- reintroduced in a new place.
                  AND surprise_level IS DISTINCT FROM 'low'
                ORDER BY hypothesis_id,
                         CASE verdict
                             WHEN 'disputed'    THEN 1
                             WHEN 'grounded'    THEN 2
                             WHEN 'unfalsified' THEN 3
                             WHEN 'superseded'  THEN 4
                             ELSE 5
                         END,
                         decided_at DESC, id DESC
            )
            SELECT
                COUNT(*) FILTER (WHERE verdict = 'grounded')     AS grounded,
                COUNT(*) FILTER (WHERE verdict = 'disputed')     AS disputed,
                COUNT(*) FILTER (WHERE verdict = 'unfalsified')  AS unfalsified,
                COUNT(*) FILTER (WHERE verdict = 'superseded')   AS superseded,
                (SELECT COUNT(*) FROM symbol_hypothesis_verdicts
                 WHERE decided_at > NOW() - make_interval(days => $1)) AS ledger_rows,
                -- Rows the gradable filter excluded. Reported rather than
                -- dropped so ledger_rows still reconciles against the rates.
                (SELECT COUNT(*) FROM symbol_hypothesis_verdicts
                 WHERE decided_at > NOW() - make_interval(days => $1)
                   AND surprise_level IS NOT DISTINCT FROM 'low') AS nongradable
            FROM latest
            """,
            window,
        )
        if not row:
            return out
        # Read EVERY column before clearing the flag — the same asymmetry that
        # was fixed in self_confirmation_stats and missed here. Clearing first
        # meant a mid-read failure (an unexpected row shape) returned
        # ledger_unavailable=False alongside all-zero counts, asserting the
        # ledger was fine when the read had failed halfway.
        g, d, u = row["grounded"] or 0, row["disputed"] or 0, row["unfalsified"] or 0
        _superseded = row["superseded"] or 0
        _rows = row["ledger_rows"] or 0
        _nongradable = row["nongradable"] or 0
        resolved = g + d
        out["ledger_unavailable"] = False
        out.update(ledger_grounded=g, ledger_disputed=d, ledger_unfalsified=u,
                   # NB an UNDERCOUNT by design: the precedence collapse ranks
                   # superseded last, so a hypothesis that was disputed or
                   # grounded before being superseded is counted under that
                   # earlier verdict. Read this as "terminated ONLY by
                   # supersession", not "ever superseded" — ledger_rows and
                   # ledger_reversals describe the rest.
                   ledger_superseded=_superseded,
                   ledger_resolved=resolved,
                   # Rows vs hypotheses: a gap means reversals happened, which is
                   # itself a signal that belief revision is occurring.
                   ledger_rows=_rows,
                   ledger_nongradable=_nongradable,
                   # Reversals are counted over the GRADABLE rows the rates use,
                   # so the non-gradable rows must come out of the row count
                   # first or every hole-pointer reads as a reversal.
                   ledger_reversals=max(
                       (_rows - _nongradable) - (g + d + u + _superseded), 0))
        if resolved >= config.settings.hypothesis_min_resolved_sample:
            # Same two guards as hit_rate_v06: a revision rate is undefined
            # until a revision has been observed in both directions.
            out["ledger_hit_rate"] = round(g / resolved, 3) if d > 0 else None
            out["ledger_refutation_rate"] = round(d / resolved, 3)
        return out
    except Exception as e:  # noqa: BLE001 — pre-032 schemas
        log.debug("ledger_rates unavailable: %s", e)
        return out


async def hypothesis_stats(pool: asyncpg.Pool) -> dict:
    """Return hypothesis metrics.

    0.5.5: hit_rate is now computed over *gradable* hypotheses only —
    those with `surprise_level != 'low'`. Hole-bridge hypotheses are
    tagged 'low' (see dreamstate._hypothesize_holes) because they're
    structural pointers, not testable claims; including them in
    hit_rate dragged the figure toward zero on any deployment with
    dreamstate running, which gave the appraiser a misleading signal.

    0.6.0 Stage B: introduces hit_rate_v06 = grounded / (grounded +
    disputed). This is the honest belief-revision rate — counts only
    hypotheses where the system has actually formed a terminal belief
    one way or the other. Speculative-but-still-pending hypotheses
    don't drag the rate down; disputed ones explicitly count in the
    denominator. The legacy `hit_rate` is kept unchanged for
    backwards compatibility with downstream observers; new dashboards
    should switch to `hit_rate_v06`. Also exposes evidence_score
    statistics so operators can see *belief strength*, not just status.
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

    # 0.6.0 Stage B: hit_rate_v06 + by_type breakdown + evidence stats.
    # Wrapped in try/except so deployments on pre-0.6.0 schemas still
    # get the legacy fields without crashing.
    # 0.6.0 Stage F: competition_count is the number of speculative
    # rows that have at least one competitor — visible in the stats so
    # operators can see how many hypotheses are explanation-alternatives.
    hit_rate_v06: float | None = None
    # Default assumes the v06 query never ran (pre-0.6.0 schema / query error).
    # "I could not compute this" is a different statement from "I computed it
    # and the sample was too small", and an operator needs to tell them apart.
    hit_rate_v06_reason: str | None = "uncomputable"
    refutation_rate: float | None = None
    resolved = 0
    disputed = 0
    by_type: dict[str, int] = {}
    average_evidence_score = 0.0
    competition_count = 0
    try:
        v06_row = await pool.fetchrow(
            """
            SELECT
                COUNT(*) FILTER (WHERE surprise_level IS DISTINCT FROM 'low'
                                 AND status = 'grounded')                AS grounded,
                COUNT(*) FILTER (WHERE surprise_level IS DISTINCT FROM 'low'
                                 AND status = 'disputed')                AS disputed,
                COUNT(*) FILTER (WHERE surprise_level IS DISTINCT FROM 'low'
                                 AND status IN ('grounded', 'disputed')) AS resolved,
                AVG(evidence_score) FILTER (WHERE status = 'speculative')
                    AS avg_evidence_score
            FROM symbol_hypotheses
            """
        )
        if v06_row:
            resolved = v06_row["resolved"] or 0
            disputed = v06_row["disputed"] or 0
            # Phase 0. hit_rate_v06 claims to be "the honest belief-revision
            # rate", so it must be undefined when no belief has ever been
            # revised. TWO guards, and the second is the important one:
            #
            #   sample  — below hypothesis_min_resolved_sample the ratio is
            #             noise.
            #   variety — with disputed == 0 the ratio is not a revision rate
            #             at all. It cannot distinguish "this loop is always
            #             right" from "this loop cannot detect being wrong",
            #             and on every deployment measured so far it has been
            #             the latter (refutation was structurally unreachable).
            #
            # A sample floor alone does NOT catch this: a reference deployment sat at exactly
            # 20 grounded / 0 disputed, cleared a 20-row floor, and reported a
            # flawless 1.000. `hit_rate` (grounded/gradable) remains available
            # and unguarded for anyone who wants the raw proportion.
            #
            # NOTE both rates here are over the LIVE table and stay retention-
            # biased (disputed pruned 6.4x faster than grounded); the
            # ledger_* rates from the append-only verdict ledger are the
            # unbiased ones.
            _enough = resolved >= config.settings.hypothesis_min_resolved_sample
            if not _enough:
                hit_rate_v06_reason = "insufficient_sample"
            elif disputed == 0:
                hit_rate_v06_reason = "no_refutation_observed"
            else:
                hit_rate_v06_reason = None
            _reportable = _enough and disputed > 0
            hit_rate_v06 = (
                round((v06_row["grounded"] or 0) / resolved, 3)
                if _reportable else None
            )
            # refutation_rate needs no variety guard — a zero refutation rate
            # over a real sample IS the finding, and suppressing it would hide
            # exactly what we are trying to surface.
            refutation_rate = round(disputed / resolved, 3) if _enough else None
            average_evidence_score = round(
                float(v06_row["avg_evidence_score"] or 0.0), 3,
            )

        type_rows = await pool.fetch(
            "SELECT hypothesis_type, COUNT(*) AS cnt "
            "FROM symbol_hypotheses GROUP BY hypothesis_type",
        )
        by_type = {r["hypothesis_type"]: r["cnt"] for r in type_rows}

        # Stage F competition count
        comp_count = await pool.fetchval(
            """
            SELECT COUNT(*) FROM symbol_hypotheses
            WHERE status = 'speculative'
              AND competes_with IS NOT NULL
              AND jsonb_array_length(competes_with) > 0
            """,
        )
        competition_count = int(comp_count or 0)
    except Exception:
        # Pre-0.6.0 schema — silently skip the new metrics.
        pass

    # Terminal-but-not-resolved statuses. These are NOT pending: the verdict
    # ledger records superseded as terminal, so counting them as unresolved
    # would make the two surfaces contradict each other.
    #
    # Must be counted over the GRADABLE population, matching the base it is
    # subtracted from. A whole-population count here (the first cut) could
    # exceed `gradable - resolved` on a dreamstate-heavy graph — hole-bridge
    # rows are surprise_level='low' and so excluded from gradable — clamping
    # `unresolved` to 0 while hundreds of gradable rows were still pending.
    terminal_other = 0
    try:
        terminal_other = await pool.fetchval(
            "SELECT COUNT(*) FROM symbol_hypotheses "
            "WHERE surprise_level IS DISTINCT FROM 'low' "
            "  AND status IN ('superseded', 'archived', 'unfalsified')"
        ) or 0
    except Exception as e:  # noqa: BLE001 — pre-0.6.0 schema
        log.debug("gradable terminal_other unavailable: %s", e)

    def _n(d: dict, key: str):
        """A count is None when its read failed, the value otherwise."""
        return None if d.get("unavailable") else d.get(key)

    # Phase 0 additions. Each is best-effort: a metric that cannot be computed
    # on this deployment reports None, never a fabricated 0.0.
    (unfalsifiable_rate, unmatchable_predicates, edge_predicates,
     unfalsifiable_unavailable) = await unfalsifiable_predicate_rate(pool)
    self_conf = await self_confirmation_stats(pool)
    sm_rate, sm_count, sm_total, sm_unresolvable = await self_model_endpoint_rate(pool)
    ledger = await ledger_rates(pool)

    return {
        "total": total,
        "by_status": by_status,
        "by_type": by_type,
        "gradable": gradable,
        "grounded_gradable": grounded_gradable,
        "hit_rate": hit_rate,
        "hit_rate_v06": hit_rate_v06,
        "average_evidence_score": average_evidence_score,
        "competition_count": competition_count,
        # ── Phase 0: is this loop actually learning? ──
        # Both over the GRADABLE population, matching hit_rate_v06's
        # denominator. Two earlier cuts were wrong: subtracting a gradable
        # `resolved` from a whole-population `total`, and then counting
        # superseded/archived rows as still-pending even though the ledger
        # records them as terminal. `unresolved` now means what it says —
        # gradable rows with no terminal outcome of any kind.
        "resolved": resolved,
        "unresolved": max(gradable - resolved - terminal_other, 0),
        "gradable_population_note": (
            "resolved/unresolved are over `gradable`; `resolved` is "
            "grounded+disputed, `unresolved` excludes superseded/archived"),
        "refutation_rate": refutation_rate,
        # Why hit_rate_v06 is None, so an operator never has to guess:
        # 'insufficient_sample' | 'no_refutation_observed' | None (reported).
        "hit_rate_v06_reason": hit_rate_v06_reason,
        "unfalsifiable_rate": unfalsifiable_rate,
        "unfalsifiable_unavailable": unfalsifiable_unavailable,
        "unmatchable_predicates": unmatchable_predicates,
        "edge_appearance_predicates": edge_predicates,
        "self_confirmed_rate": self_conf["self_confirmed_rate"],
        # None (not 0) when the read failed, matching the convention the other
        # Phase 0 surfaces use: a count of 0 asserts an answer.
        "self_confirmed_evidence": _n(self_conf, "self_derived"),
        "self_confirmed_own_journal": _n(self_conf, "own_journal"),
        "self_confirmed_hypotheses": _n(self_conf, "affected_hypotheses"),
        "grounding_evidence_rows": _n(self_conf, "evidence_rows"),
        "grounding_evidence_unjoined": _n(self_conf, "unjoined_evidence"),
        "self_confirmation_unavailable": self_conf["unavailable"],
        "self_model_endpoint_rate": sm_rate,
        "self_model_endpoint_count": sm_count,
        # The denominator, so the rate is auditable, plus the rows that could
        # not be classified at all (endpoint no longer resolves). None on both
        # means the query itself failed.
        "self_model_endpoint_total": sm_total,
        "self_model_endpoint_unresolvable": sm_unresolvable,
        "min_resolved_sample": config.settings.hypothesis_min_resolved_sample,
        **ledger,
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
    store: bool = True,
    max_results: int | None = None,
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
            dreamstate's Item G filter — see .dev-notes/0.5.1-implementation-plan.md.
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
            pool_for_evidence=pool,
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

    # 0.6.0 final codex P2: enforce caller-supplied max_results BEFORE
    # storage so callers using max_per_shape get the right number of
    # rows persisted (not more). Default of None means no extra cap;
    # the per-prompt MAX_PER_ACTIVATION already applied.
    if max_results is not None and max_results >= 0:
        scored = scored[:max_results]

    # Store. The `store` flag is the dry-run path for
    # SymbolGraph.hypothesize(store=False) — the cascade still runs
    # and returns candidates, but nothing is persisted.
    if scored and store:
        await store_hypotheses(pool, scored)

    elapsed = time.monotonic() - t0
    log.info(
        f"Hypothesis cascade: {stage1_count} paths → {stage2_count} after filter "
        f"→ {len(scored)} {'stored' if store else 'returned (dry-run)'} ({elapsed:.1f}s)"
    )
    return scored


# ── 0.6.0 Stage C: Abductive generator ──────────────────────


async def generate_abductive_hypotheses(
    pool: asyncpg.Pool,
    activation_result,  # ActivationResult — from spread_activation on the observation
    observation: dict,
    client: httpx.AsyncClient | None = None,
    backend_url: str | None = None,
    model: str | None = None,
    *,
    domain: str | None = None,
    max_hypotheses: int | None = None,
    store: bool = True,
) -> list[HypothesisCandidate]:
    """Propose candidate causes for an unexpected observation.

    This is the abductive shape — the system's reactive hypothesis path.
    Unlike generate_hypotheses (path_bridge), the seed is a single
    observation rather than an endpoint pair. The LLM is asked to pick
    among activated candidate causes drawn from the causal graph.

    Args:
        pool: asyncpg pool — used to read candidate-cause metadata.
        activation_result: A pre-computed ActivationResult from calling
            spread_activation(pool, observation_embedding, ...,
            params=ActivationParams(edge_type_filter=CAUSAL_EDGE_TYPES,
                                    interventional=True)).
            The caller is responsible for running the activation so the
            generator stays purely synthesis-side.
        observation: One of:
            {'kind': 'prediction_failed', 'prediction_id': N,
             'description': "..."}
            {'kind': 'hypothesis_disputed', 'hypothesis_id': N,
             'description': "..."}
            {'kind': 'extraction_contradiction', 'description': "..."}
        client / backend_url / model: LLM access. If None, returns []
            (no fallback to novelty-only — abductive requires LLM
            reasoning, no useful output without it).
        domain: Optional domain hint (e.g. "physics", "pharmacology")
            threaded into the prompt.
        max_hypotheses: Override config.settings.hypothesis_abductive_max_hypotheses.

    Returns the stored HypothesisCandidate list. surprise_source is
    populated from the observation so the lineage is traceable.
    """
    if client is None or backend_url is None or model is None:
        log.debug("Abductive: LLM unavailable, skipping (no novelty fallback)")
        return []

    activated = getattr(activation_result, "activated_nodes", [])
    if not activated:
        log.debug("Abductive: empty activation result, skipping")
        return []

    max_n = max_hypotheses or config.settings.hypothesis_abductive_max_hypotheses
    candidates = await _build_abductive_candidates(pool, activated, max_n * 3)
    if not candidates:
        log.debug("Abductive: no candidate causes with outgoing causal edges")
        return []

    obs_desc = (observation.get("description") or "").strip()
    obs_kind = (observation.get("kind") or "unknown").strip()

    graph_evidence = "\n".join(
        f"  {i+1}. [{c['label']}] ({c['node_type']}) — "
        f"outgoing: {', '.join(c['causal_edge_summary'])}"
        for i, c in enumerate(candidates[:max_n * 3])
    )

    prompt = ABDUCTIVE_PROMPT.format(
        domain=domain or "general",
        observation_description=obs_desc,
        observation_kind=obs_kind,
        graph_evidence=graph_evidence,
        max_hypotheses=max_n,
    )

    try:
        async with viz_llm("hypothesis", REGION_PARIETAL, model=model):
            resp = await client.post(
                f"{backend_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": config.settings.hypothesis_abductive_max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=90.0,
            )
            resp.raise_for_status()
            await viz_record_usage(resp.json().get("usage"), model=model)
        raw = resp.json()["choices"][0]["message"].get("content", "")
    except Exception as e:
        log.warning("Abductive: LLM call failed: %s", e)
        return []

    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        data = json.loads(text)
    except Exception as e:
        log.warning("Abductive: JSON parse failed: %s", e)
        return []

    raw_candidates = data.get("candidates") or []
    if not isinstance(raw_candidates, list):
        return []

    label_to_candidate = {c["label"]: c for c in candidates}
    scored: list[HypothesisCandidate] = []
    for raw_c in raw_candidates[:max_n]:
        if not isinstance(raw_c, dict):
            continue
        anchor = (raw_c.get("anchor_concept") or "").strip()
        cand_meta = label_to_candidate.get(anchor)
        if cand_meta is None:
            # LLM picked something not in the candidate list — skip
            # rather than fabricate node IDs. Log so deployments can
            # tune the prompt if this happens often.
            log.debug("Abductive: LLM picked non-candidate '%s'", anchor)
            continue

        try:
            plausibility = float(raw_c.get("plausibility", 0))
        except (TypeError, ValueError):
            plausibility = 0.0
        surprise = (raw_c.get("surprise_level") or "").strip().lower()
        if surprise not in ("low", "moderate", "high"):
            surprise = "moderate"  # abductive surprise default — these
                                   # are reactive by nature

        hypothesis_text = (raw_c.get("hypothesis") or "").strip()
        mechanism = (raw_c.get("mechanism") or "").strip()
        test_text = (raw_c.get("test") or "").strip()

        # Normalise the structured predicate against the abductive
        # context — fallback anchors are the cause concept and the
        # observation description's first word.
        anchors_fallback = [anchor, obs_desc.split()[0] if obs_desc else "observation"]
        predicate = _normalise_test_predicate(
            raw_c.get("test_predicate") or {},
            fallback_anchors=anchors_fallback,
            fallback_watch_for=test_text or f"{anchor} relates to observed effect",
        )

        c = HypothesisCandidate(
            path_node_ids=[cand_meta["id"]],
            path_labels=[anchor],
            path_edge_types=[],
            path_edge_ids=[],
            hop_count=1,
            novelty_score=0.5,  # abductive novelty isn't path-based;
                                # the surprise event itself is the signal
            plausibility=plausibility,
            confidence=round(plausibility, 3),
            description=(
                f"{hypothesis_text} — {mechanism}"
                if hypothesis_text and mechanism
                else (hypothesis_text or mechanism or anchor)
            ),
            mechanism=mechanism,
            test_description=test_text,
            surprise_level=surprise,
            test_predicate=predicate,
            surprise_source={
                "kind": obs_kind,
                "observation": obs_desc[:200],
                **{k: v for k, v in observation.items()
                   if k in ("prediction_id", "hypothesis_id", "ltm_id",
                            "triple_a_id", "triple_b_id")},
            },
            hypothesis_type="abductive",
            domain=domain,
            seed_query=obs_desc[:200],
        )
        scored.append(c)
        await viz_emit(
            "hypothesis.generated",
            {"kind": c.hypothesis_type, "description": (c.description or "")[:300], "novelty": c.novelty_score},
        )

    if scored and store:
        await store_hypotheses(pool, scored)

    if raw_candidates and not scored:
        # Phase 0: the LLM DID answer but every candidate was dropped — almost
        # always because `anchor_concept` did not match a label in the
        # candidate list exactly. Distinguish that from "the LLM returned
        # nothing", which is a different failure with a different fix.
        log.info(
            "Abductive: LLM returned %d candidate(s) but 0 survived anchor "
            "matching — check anchor_concept against the candidate labels",
            len(raw_candidates),
        )
    log.info(
        "Abductive: %d candidate causes %s for surprise (%s)",
        len(scored), "stored" if store else "returned (dry-run)", obs_kind,
    )
    return scored


async def _build_abductive_candidates(
    pool: asyncpg.Pool,
    activated_nodes,
    limit: int,
) -> list[dict]:
    """Pick the top-N candidate causes from an activation result.

    A candidate cause is an activated node with outgoing causal edges
    (the ones that could produce the observation if traversed forward).
    Ranks by activation strength so the LLM sees the most-activated
    options first.
    """
    causal_set = config.CAUSAL_EDGE_TYPES
    candidates: list[dict] = []
    ranked = sorted(activated_nodes,
                    key=lambda n: getattr(n, "activation", 0.0),
                    reverse=True)
    for node in ranked[: limit * 2]:  # over-fetch; some won't have causal out-edges
        try:
            rows = await pool.fetch(
                """
                SELECT edge_type, target_id
                FROM symbol_edges
                WHERE source_id = $1
                  AND edge_type = ANY($2::text[])
                LIMIT 10
                """,
                node.id, list(causal_set),
            )
        except Exception:
            continue
        if not rows:
            continue
        causal_edges = [r["edge_type"] for r in rows]
        candidates.append({
            "id": node.id,
            "label": getattr(node, "label", f"node_{node.id}"),
            "node_type": getattr(node, "node_type", "concept"),
            "activation": float(getattr(node, "activation", 0.0)),
            "causal_edge_summary": causal_edges[:5],
        })
        if len(candidates) >= limit:
            break
    return candidates


async def count_recent_abductive(pool: asyncpg.Pool, source_kind: str) -> int:
    """Count abductive hypotheses generated in the last hour for a
    given surprise_source.kind. Used by the bridge to rate-limit
    abductive generation against event storms (default 20/hour).
    """
    try:
        return await pool.fetchval(
            """
            SELECT COUNT(*) FROM symbol_hypotheses
            WHERE hypothesis_type = 'abductive'
              AND surprise_source @> jsonb_build_object('kind', $1::text)
              AND created_at > NOW() - INTERVAL '1 hour'
            """,
            source_kind,
        ) or 0
    except Exception:
        return 0


# ── 0.6.0 Stage D: Additional hypothesis shapes ──────────────
#
# Four more shape generators, all writing to symbol_hypotheses with
# their own hypothesis_type. Each fits into the closed loop from
# Stage B automatically — the structured test_predicate they emit is
# consumed by auto_ground_hypotheses regardless of shape.
#
#   mechanistic            — fires for causal edges with no mechanism
#                            ("how does X→Y actually work?")
#   counterfactual         — fires for highly-grounded causal chains
#                            ("what changes if seed varies?")
#   exception              — fires for schema violations
#                            ("under what conditions does the rule fail?")
#   analogical_completion  — fires for cross-region analogies
#                            ("predicted target features matching source")


# Shared prompt header — the common preamble all four shapes use so
# the LLM gets consistent framing.
_SHAPE_PROMPT_HEADER = (
    "You are reasoning about a knowledge graph in the domain of {domain}.\n"
)


MECHANISTIC_PROMPT = _SHAPE_PROMPT_HEADER + """\

The graph has a causal edge that lacks a documented mechanism:

  [{subject}] --{edge_type}--> [{object}]
  current mechanism field: (empty)

Your task is to propose the most likely mechanism — the intermediate
steps or processes that connect subject to object. Be specific; "the
mechanism" is the chain of *events or intermediate causes*, not just
restating the link.

Respond with ONLY a JSON object (no other text):
{{
  "hypothesis": "<one-sentence statement of the proposed mechanism>",
  "mechanism": "<the chain of intermediate causes — sentence or two>",
  "test": "<observation that would confirm this is the mechanism>",
  "surprise_level": "low" | "moderate" | "high",
  "plausibility": <0.0-1.0>,
  "test_predicate": {{
    "kind": "ltm_observation" | "edge_appearance",
    "anchors": ["{subject}", "{object}"],
    "watch_for": "<specific intermediate observation>",
    "polarity": "confirms" | "refutes",
    "ltm_query_hint": "<short phrase for embedding search>"
  }}
}}"""


COUNTERFACTUAL_PROMPT = _SHAPE_PROMPT_HEADER + """\

The graph has a grounded causal chain:

  {causal_chain}

Consider a counterfactual: what if [{pivot_node}] were different (its
absence, a stronger variant, a different polarity)? Propose the most
informative way the downstream would change.

This is a *testable* counterfactual — propose something the system
could check by observing variation in the pivot node over time, not a
purely philosophical alternative.

Respond with ONLY a JSON object (no other text):
{{
  "hypothesis": "<one-sentence statement of the counterfactual claim>",
  "mechanism": "<why this counterfactual would change downstream>",
  "test": "<observation showing the variation>",
  "surprise_level": "low" | "moderate" | "high",
  "plausibility": <0.0-1.0>,
  "test_predicate": {{
    "kind": "ltm_observation" | "edge_appearance",
    "anchors": ["{pivot_node}", "{downstream_target}"],
    "watch_for": "<observation distinguishing the counterfactual>",
    "polarity": "confirms" | "refutes",
    "ltm_query_hint": "<short phrase>"
  }}
}}"""


EXCEPTION_PROMPT = _SHAPE_PROMPT_HEADER + """\

The graph holds this rule, induced from multiple observations:

  Rule: {rule_description}

A new observation appears to violate it:

  Counterexample: {counterexample_description}

Your task is to propose the conditions under which the rule fails —
what is special about the counterexample? What attribute distinguishes
it from the cases that supported the rule?

Respond with ONLY a JSON object (no other text):
{{
  "hypothesis": "<one-sentence statement of the exception condition>",
  "mechanism": "<why the rule's normal mechanism is blocked/altered>",
  "test": "<observation showing the distinguishing condition>",
  "surprise_level": "low" | "moderate" | "high",
  "plausibility": <0.0-1.0>,
  "test_predicate": {{
    "kind": "ltm_observation",
    "anchors": ["{rule_anchor}", "exception_condition"],
    "watch_for": "<other instances exhibiting the same exception>",
    "polarity": "confirms" | "refutes",
    "ltm_query_hint": "<short phrase>"
  }}
}}"""


ANALOGICAL_COMPLETION_PROMPT = _SHAPE_PROMPT_HEADER + """\

The system found a structural analogy between two regions of the
graph:

  Source region: {source_region}
  Target region: {target_region}
  Mapping: {mapping_summary}

The source region has features the target region lacks. Propose which
feature is most likely to also exist in the target region — i.e.,
predict that the analogy will hold for one more attribute.

Respond with ONLY a JSON object (no other text):
{{
  "hypothesis": "<one-sentence prediction about the target region>",
  "mechanism": "<why the analogy should extend to this feature>",
  "test": "<observation that would confirm the predicted feature>",
  "surprise_level": "low" | "moderate" | "high",
  "plausibility": <0.0-1.0>,
  "test_predicate": {{
    "kind": "edge_appearance" | "ltm_observation",
    "anchors": ["{target_anchor}", "{predicted_feature}"],
    "watch_for": "<observation showing the predicted feature>",
    "polarity": "confirms" | "refutes",
    "ltm_query_hint": "<short phrase>"
  }}
}}"""


async def _call_shape_llm(
    client, backend_url: str, model: str, prompt: str,
) -> dict | None:
    """Common LLM invocation for shape generators. Returns parsed JSON
    or None on any failure. Mirrors the abductive generator's pattern
    so future shape additions stay terse."""
    try:
        async with viz_llm("hypothesis", REGION_PARIETAL, model=model):
            resp = await client.post(
                f"{backend_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": config.settings.hypothesis_shape_max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            await viz_record_usage(resp.json().get("usage"), model=model)
        raw = resp.json()["choices"][0]["message"].get("content", "")
    except Exception as e:
        log.warning("shape LLM call failed: %s", e)
        return None

    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(text)
    except Exception as e:
        log.warning("shape JSON parse failed: %s", e)
        return None


def _candidate_from_llm_response(
    data: dict,
    *,
    hypothesis_type: str,
    path_node_ids: list[int],
    path_labels: list[str],
    path_edge_types: list[str],
    path_edge_ids: list[int],
    fallback_anchors: list[str],
    surprise_source: dict | None = None,
    domain: str | None = None,
    seed_query: str = "",
    default_surprise: str = "moderate",
) -> HypothesisCandidate:
    """Convert an LLM JSON response into a HypothesisCandidate for any
    Stage D shape. Centralises the parsing so each shape generator
    only needs to construct its prompt + provide its seed metadata."""
    try:
        plausibility = float(data.get("plausibility", 0))
    except (TypeError, ValueError):
        plausibility = 0.0
    surprise = (data.get("surprise_level") or "").strip().lower()
    if surprise not in ("low", "moderate", "high"):
        surprise = default_surprise

    hypothesis_text = (data.get("hypothesis") or "").strip()
    mechanism = (data.get("mechanism") or "").strip()
    test_text = (data.get("test") or "").strip()

    predicate = _normalise_test_predicate(
        data.get("test_predicate") or {},
        fallback_anchors=fallback_anchors,
        fallback_watch_for=test_text or hypothesis_text,
    )

    return HypothesisCandidate(
        path_node_ids=path_node_ids,
        path_labels=path_labels,
        path_edge_types=path_edge_types,
        path_edge_ids=path_edge_ids,
        hop_count=max(1, len(path_node_ids) - 1),
        novelty_score=0.5,
        plausibility=plausibility,
        confidence=round(plausibility, 3),
        description=(
            f"{hypothesis_text} — {mechanism}" if hypothesis_text and mechanism
            else (hypothesis_text or mechanism or "")
        ),
        mechanism=mechanism,
        test_description=test_text,
        surprise_level=surprise,
        test_predicate=predicate,
        surprise_source=surprise_source or {},
        hypothesis_type=hypothesis_type,
        domain=domain,
        seed_query=seed_query,
    )


# ── Mechanistic — fires for causal edges with empty mechanism ──


async def generate_mechanistic_hypotheses(
    pool: asyncpg.Pool,
    client: httpx.AsyncClient | None = None,
    backend_url: str | None = None,
    model: str | None = None,
    *,
    domain: str | None = None,
    limit: int | None = None,
) -> list[HypothesisCandidate]:
    """Find causal edges whose mechanism field is empty and propose one.

    Cheap autonomous shape — the candidate set is a SQL query, no
    activation needed. Called from dreamstate after the path_bridge
    cascade.
    """
    if client is None or backend_url is None or model is None:
        return []
    max_n = limit or config.HYPOTHESIS_MAX_PER_ACTIVATION

    try:
        edges = await pool.fetch(
            """
            SELECT e.id AS edge_id, e.source_id, e.target_id, e.edge_type,
                   s.label AS subject_label, t.label AS object_label
            FROM symbol_edges e
            JOIN symbol_nodes s ON e.source_id = s.id
            JOIN symbol_nodes t ON e.target_id = t.id
            WHERE e.edge_type = ANY($1::text[])
              AND (
                  e.metadata IS NULL
                  OR NOT e.metadata ? 'mechanism'
                  OR e.metadata->>'mechanism' = ''
              )
              AND NOT s.archived AND NOT t.archived
            ORDER BY RANDOM()
            LIMIT $2
            """,
            list(config.CAUSAL_EDGE_TYPES), max_n,
        )
    except Exception as e:
        log.warning("mechanistic: edge fetch failed: %s", e)
        return []

    if not edges:
        # Phase 0: say WHY nothing happened. This generator selects causal
        # edges with an EMPTY mechanism field, but CAUSAL_EXTRACTION_ADDENDUM
        # makes mechanism mandatory at extraction — so on any deployment with
        # causal bias on, the pool is empty every single cycle and the shape
        # has never once produced a hypothesis. Silent `return []` made that
        # indistinguishable from "quiet cycle" for six months.
        log.info("mechanistic: candidate pool empty (no causal edge lacks a "
                 "mechanism) — shape produced nothing this cycle")
        return []

    scored: list[HypothesisCandidate] = []
    for e in edges:
        prompt = MECHANISTIC_PROMPT.format(
            domain=domain or "general",
            subject=e["subject_label"],
            object=e["object_label"],
            edge_type=e["edge_type"],
        )
        data = await _call_shape_llm(client, backend_url, model, prompt)
        if data is None:
            continue
        c = _candidate_from_llm_response(
            data,
            hypothesis_type="mechanistic",
            path_node_ids=[e["source_id"], e["target_id"]],
            path_labels=[e["subject_label"], e["object_label"]],
            path_edge_types=[e["edge_type"]],
            path_edge_ids=[e["edge_id"]],
            fallback_anchors=[e["subject_label"], e["object_label"]],
            domain=domain,
            seed_query=f"mechanism for {e['subject_label']} {e['edge_type']} {e['object_label']}",
            default_surprise="low",  # mechanism is rarely surprising;
                                      # it's filling in a known link
        )
        scored.append(c)

    if scored:
        await store_hypotheses(pool, scored)
    for _c in scored:
        await viz_emit(
            "hypothesis.generated",
            {"kind": _c.hypothesis_type, "description": (_c.description or "")[:300], "novelty": _c.novelty_score},
        )
    log.info("mechanistic: stored %d hypotheses", len(scored))
    return scored


# ── Counterfactual — fires for highly-grounded causal chains ──


async def generate_counterfactual_hypotheses(
    pool: asyncpg.Pool,
    client: httpx.AsyncClient | None = None,
    backend_url: str | None = None,
    model: str | None = None,
    *,
    domain: str | None = None,
    limit: int | None = None,
) -> list[HypothesisCandidate]:
    """For each highly-grounded causal triple, propose a counterfactual.

    Counterfactuals are most informative when the causal chain is
    well-established — propose against shaky chains and the LLM has
    no foundation to vary from. We require status='grounded' or
    groundedness>5 on the seed edge.
    """
    if client is None or backend_url is None or model is None:
        return []
    max_n = limit or 5  # smaller default — counterfactuals are expensive

    try:
        edges = await pool.fetch(
            """
            SELECT e.id AS edge_id, e.source_id, e.target_id, e.edge_type,
                   e.groundedness,
                   s.label AS subject_label, t.label AS object_label
            FROM symbol_edges e
            JOIN symbol_nodes s ON e.source_id = s.id
            JOIN symbol_nodes t ON e.target_id = t.id
            WHERE e.edge_type = ANY($1::text[])
              AND e.groundedness > 5
              AND NOT s.archived AND NOT t.archived
            ORDER BY e.groundedness DESC
            LIMIT $2
            """,
            list(config.CAUSAL_EDGE_TYPES), max_n,
        )
    except Exception as e:
        log.warning("counterfactual: edge fetch failed: %s", e)
        return []

    if not edges:
        # Phase 0: groundedness only rises on RE-extraction of the same triple,
        # so on a corpus of mostly-unique entries no causal edge ever reaches
        # the >5 gate (max observed live: 2) and this pool is permanently
        # empty. Log it so the dead shape is visible.
        log.info("counterfactual: candidate pool empty (no causal edge with "
                 "groundedness > 5) — shape produced nothing this cycle")
        return []

    scored: list[HypothesisCandidate] = []
    for e in edges:
        chain = f"[{e['subject_label']}] --{e['edge_type']}--> [{e['object_label']}]"
        prompt = COUNTERFACTUAL_PROMPT.format(
            domain=domain or "general",
            causal_chain=chain,
            pivot_node=e["subject_label"],
            downstream_target=e["object_label"],
        )
        data = await _call_shape_llm(client, backend_url, model, prompt)
        if data is None:
            continue
        c = _candidate_from_llm_response(
            data,
            hypothesis_type="counterfactual",
            path_node_ids=[e["source_id"], e["target_id"]],
            path_labels=[e["subject_label"], e["object_label"]],
            path_edge_types=[e["edge_type"]],
            path_edge_ids=[e["edge_id"]],
            fallback_anchors=[e["subject_label"], e["object_label"]],
            domain=domain,
            seed_query=f"counterfactual on {e['subject_label']}",
            default_surprise="moderate",
        )
        scored.append(c)

    if scored:
        await store_hypotheses(pool, scored)
    for _c in scored:
        await viz_emit(
            "hypothesis.generated",
            {"kind": _c.hypothesis_type, "description": (_c.description or "")[:300], "novelty": _c.novelty_score},
        )
    log.info("counterfactual: stored %d hypotheses", len(scored))
    return scored


# ── Exception — fires when extraction breaks a schema rule ──


async def generate_exception_hypothesis(
    pool: asyncpg.Pool,
    rule_description: str,
    rule_anchor: str,
    counterexample_description: str,
    client: httpx.AsyncClient,
    backend_url: str,
    model: str,
    *,
    domain: str | None = None,
    rule_node_ids: list[int] | None = None,
) -> HypothesisCandidate | None:
    """Propose conditions under which a rule fails, given a specific
    counterexample. Event-driven (not autonomous) — fired by extraction
    or schema-induction when a violation is detected."""
    prompt = EXCEPTION_PROMPT.format(
        domain=domain or "general",
        rule_description=rule_description,
        rule_anchor=rule_anchor,
        counterexample_description=counterexample_description,
    )
    data = await _call_shape_llm(client, backend_url, model, prompt)
    if data is None:
        return None

    c = _candidate_from_llm_response(
        data,
        hypothesis_type="exception",
        path_node_ids=rule_node_ids or [],
        path_labels=[rule_anchor],
        path_edge_types=[],
        path_edge_ids=[],
        fallback_anchors=[rule_anchor, "exception_condition"],
        surprise_source={
            "kind": "rule_violation",
            "rule": rule_description[:200],
            "counterexample": counterexample_description[:200],
        },
        domain=domain,
        seed_query=f"exception to: {rule_description[:80]}",
        default_surprise="moderate",
    )
    await store_hypotheses(pool, [c])
    await viz_emit(
        "hypothesis.generated",
        {"kind": c.hypothesis_type, "description": (c.description or "")[:300], "novelty": c.novelty_score},
    )
    log.info("exception: stored hypothesis for rule violation")
    return c


# ── Analogical completion — fires when analogy plugin maps regions ──


async def generate_analogical_hypotheses(
    pool: asyncpg.Pool,
    source_region: dict,   # {'label': '...', 'features': [...]}
    target_region: dict,
    mapping: dict,          # {'matched_features': [...], 'unmatched_in_target': [...]}
    client: httpx.AsyncClient,
    backend_url: str,
    model: str,
    *,
    domain: str | None = None,
    max_predictions: int = 3,
) -> list[HypothesisCandidate]:
    """For each feature present in the source region but missing from
    the target, propose that the target may have it too. Event-driven
    by the analogy plugin's analogy.found emission."""
    unmatched = mapping.get("unmatched_in_target") or []
    if not unmatched:
        return []

    target_anchor = target_region.get("label", "target")
    mapping_summary = (
        f"matched features: {', '.join(mapping.get('matched_features', []))}"
    )
    scored: list[HypothesisCandidate] = []

    for predicted_feature in unmatched[:max_predictions]:
        prompt = ANALOGICAL_COMPLETION_PROMPT.format(
            domain=domain or "general",
            source_region=source_region.get("label", "source"),
            target_region=target_anchor,
            mapping_summary=mapping_summary,
            target_anchor=target_anchor,
            predicted_feature=predicted_feature,
        )
        data = await _call_shape_llm(client, backend_url, model, prompt)
        if data is None:
            continue
        c = _candidate_from_llm_response(
            data,
            hypothesis_type="analogical_completion",
            path_node_ids=[],
            path_labels=[target_anchor, predicted_feature],
            path_edge_types=[],
            path_edge_ids=[],
            fallback_anchors=[target_anchor, predicted_feature],
            surprise_source={
                "kind": "analogy_found",
                "source_region": source_region.get("label", ""),
                "target_region": target_anchor,
                "predicted_feature": predicted_feature,
            },
            domain=domain,
            seed_query=f"analogical completion: {target_anchor} ← {source_region.get('label','')}",
            default_surprise="moderate",
        )
        scored.append(c)

    if scored:
        await store_hypotheses(pool, scored)
    for _c in scored:
        await viz_emit(
            "hypothesis.generated",
            {"kind": _c.hypothesis_type, "description": (_c.description or "")[:300], "novelty": _c.novelty_score},
        )
    log.info("analogical_completion: stored %d hypotheses", len(scored))
    return scored


# ── A4: Joint posterior over competing hypotheses ───────────


def _softmax(scores: dict[int, float], temperature: float = 1.0) -> dict[int, float]:
    """Numerically-stable softmax over {id: evidence_score}. Returns {id: posterior}
    summing to ~1.0. Empty input → {}. Non-positive temperature falls back to 1.0."""
    if not scores:
        return {}
    t = temperature if temperature > 0 else 1.0
    m = max(scores.values())
    exps = {i: math.exp((s - m) / t) for i, s in scores.items()}
    z = sum(exps.values()) or 1.0
    return {i: e / z for i, e in exps.items()}


def _exclusivity_components(spec_ids, adj):
    """Union-find the speculative ids into connected components of the exclusivity
    graph. Edges are treated as UNDIRECTED (an edge counts if EITHER endpoint
    lists the other), so a one-sided write can't change the grouping; only edges
    between two speculative members bridge (a resolved node never bridges live
    competitors). Returns list[list[int]]."""
    parent = {i: i for i in spec_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in spec_ids:
        for j in adj.get(i, ()):  # i lists j
            if j in parent:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in spec_ids:
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# Serialises recompute so two overlapping calls (e.g. the grounding sweep and a
# bridge reconcile) can't interleave partition reads/writes — an older LLM result
# landing after a newer one would otherwise clobber part of a fresher partition
# and permanently cache a mixed group no call produced (codex). nmem-sym runs one
# process per agent, so an in-process lock is sufficient.
_RECOMPUTE_LOCK = asyncio.Lock()


async def recompute_exclusivity_posteriors(
    pool, *, temperature: float | None = None,
    vllm_backends: list[str] | None = None, vllm_model: str | None = None,
    exclusivity_budget: "_ExclusivityBudget | None" = None,
) -> None:
    """Serialising entry point (see _RECOMPUTE_LOCK); body in the _locked helper."""
    async with _RECOMPUTE_LOCK:
        await _recompute_exclusivity_posteriors_locked(
            pool, temperature=temperature,
            vllm_backends=vllm_backends, vllm_model=vllm_model,
            exclusivity_budget=exclusivity_budget,
        )


async def _recompute_exclusivity_posteriors_locked(
    pool, *, temperature: float | None = None,
    vllm_backends: list[str] | None = None, vllm_model: str | None = None,
    exclusivity_budget: "_ExclusivityBudget | None" = None,
) -> None:
    """Idempotent FULL recompute of competitor posteriors (T015). Once per pass.

    The posterior is a distribution over genuine MUTUALLY-EXCLUSIVE alternatives,
    not merely topically-overlapping claims. `competes_with` is the topical
    (same-node, same-type) candidate set; an LLM PARTITIONS each competition
    component into DISJOINT exclusive groups (`exclusive_group` = the min member
    id, cached). The posterior is one softmax(evidence_score) per group. Because
    the groups are disjoint, a single posterior column represents them exactly and
    pairwise NON-TRANSITIVITY ("x>0" vs "x<=0" vs "x>10") can't force compatible
    claims to compete — the flaw of connected-component grouping (codex).

    Being a full recompute from current state, it is immune to the incremental-
    maintenance hazards a per-transition update suffers (missed neighbours,
    reconciliation losers left stale, order-dependent splits): it re-derives every
    posterior each pass. Partitioning is cached (`exclusivity_judged`) and re-run
    only for a component with an unjudged member (a newcomer), bounded by a shared
    per-pass call budget. A component that can't be partitioned now (LLM off /
    budget spent / oversize / bad response) yields no groups → posteriors NULL
    (conservative). Best-effort — never blocks grounding.
    """
    try:
        t = (config.settings.hypothesis_posterior_temperature
             if temperature is None else temperature)
        # Always bound partitioning — a caller that omits a budget (e.g. the
        # bridge reconcile path) must NOT turn this into an unbounded run of LLM
        # calls over the whole backlog (codex P1).
        if exclusivity_budget is None:
            exclusivity_budget = _ExclusivityBudget(
                remaining=config.settings.hypothesis_supersession_llm_max_per_cycle)

        # All speculative competitive rows + grouping state, ordered by the
        # partition-attempt stamp (NULLS FIRST = never-attempted first). Components
        # are attempted in this order, and every attempt (success OR failure)
        # stamps its members, so a component that keeps failing rotates to the BACK
        # and can't consume the per-pass budget every pass and starve components
        # that would succeed (codex) — while a transient failure is still retried
        # once it is least-recent again.
        rows = await pool.fetch(
            "SELECT id, description, evidence_score, competes_with, "
            "exclusivity_judged, exclusive_group FROM symbol_hypotheses "
            "WHERE status = 'speculative' AND ("
            "  (competes_with IS NOT NULL AND jsonb_array_length(competes_with) > 0)"
            # A cached exclusive-group member must be fetched even if its OWN
            # competes_with is now empty (a one-sided link, or a compatible bridge
            # that connected it resolved), else its valid posterior is cleared and
            # its group is silently severed (codex).
            "  OR exclusive_group IS NOT NULL)"
            "ORDER BY exclusivity_attempted_at ASC NULLS FIRST, id ASC",
        )
        spec = {r["id"]: r for r in rows}
        # Include speculative endpoints REFERENCED by a competes_with link but not
        # fetched above — mark_competitors writes each side separately and swallows
        # a reverse-write failure, so A may list B while B's competes_with is empty
        # (a one-sided link). Without B, A would be treated as a singleton and the
        # pair never judged together (codex).
        referenced: set[int] = set()
        for r in rows:
            raw = r["competes_with"]
            cw = json.loads(raw) if isinstance(raw, str) else (raw or [])
            referenced.update(int(x) for x in cw)
        missing = [i for i in referenced if i not in spec]
        if missing:
            extra = await pool.fetch(
                "SELECT id, description, evidence_score, competes_with, "
                "exclusivity_judged, exclusive_group FROM symbol_hypotheses "
                "WHERE id = ANY($1::bigint[]) AND status = 'speculative'",
                missing,
            )
            for r in extra:
                spec.setdefault(r["id"], r)
        # Build an UNDIRECTED adjacency among speculative rows. Two rows are in the
        # same PARTITION UNIT if they compete_with-connect (an edge from either
        # side connects the pair — one-sided links still form one component) OR
        # they already share a cached exclusive_group. The group-cohesion edges
        # keep an exclusive group together as ONE unit even after a compatible
        # bridge resolved and split their topical component, so a newcomer joining
        # one side re-partitions the FULL group rather than severing it (codex).
        adj_sets: dict[int, set[int]] = {i: set() for i in spec}
        for i, r in spec.items():
            raw = r["competes_with"]
            cw = json.loads(raw) if isinstance(raw, str) else (raw or [])
            for x in cw:
                x = int(x)
                if x in spec:
                    adj_sets[i].add(x)
                    adj_sets[x].add(i)
        by_group: dict[int, list[int]] = {}
        for i, r in spec.items():
            g = r["exclusive_group"]
            if g is not None:
                by_group.setdefault(int(g), []).append(i)
        for members in by_group.values():
            for m in members[1:]:                     # chain each to the first member
                adj_sets[members[0]].add(m)
                adj_sets[m].add(members[0])
        adj: dict[int, list[int]] = {i: list(s) for i, s in adj_sets.items()}

        backends = vllm_backends or config.settings.vllm_backends
        model = vllm_model or config.settings.vllm_model
        # Partitioning is independent of the SUPERSESSION policy — it only needs an
        # LLM (the caller already gates on hypothesis_posterior_enabled) (codex).
        can_partition = bool(backends and model)

        # list(spec) preserves the fair-rotation fetch order, so components are
        # attempted in a rotating order across passes (see the ORDER BY above).
        components = _exclusivity_components(list(spec), adj)

        # ── Partition each competition component into disjoint exclusive groups ──
        group_of: dict[int, int] = {}   # hypothesis id → its exclusive_group key
        for comp in components:
            # A component needs (re)partitioning when any member is unjudged (a
            # newcomer) OR is judged but has NO group key — a successful partition
            # always assigns every member a key, so a judged+NULL row is a corrupt
            # / mid-upgrade state (e.g. exclusivity_judged carried over from the
            # 038 pairwise model before exclusive_group existed) that must NOT be
            # treated as cached, or its posterior stays NULL forever (codex).
            if any((not spec[i]["exclusivity_judged"])
                   or spec[i]["exclusive_group"] is None for i in comp):
                # Do it if we can and the budget allows; otherwise skip (its
                # members stay out of a group this pass → NULL).
                claims = [{"id": i, "description": spec[i]["description"]}
                          for i in sorted(comp)]
                # Eligibility BEFORE charging the budget — an oversize component
                # (too many claims / an over-long claim) makes no LLM call, so it
                # must not consume a budget unit and starve a valid component that
                # is visited later in the same order every pass (codex).
                eligible = (len(claims) <= _PARTITION_MAX_CLAIMS and all(
                    len(str(c["description"] or "")) <= _EXCL_MAX_DESC
                    for c in claims))
                if not can_partition or not eligible \
                        or exclusivity_budget.remaining <= 0:
                    continue
                exclusivity_budget.remaining -= 1
                partition = await _llm_partition_exclusive_groups(
                    list(backends), model, claims)
                if partition is None:
                    # Stamp the attempt so a persistently-failing component rotates
                    # to the back next pass (leaves exclusivity_judged FALSE →
                    # retried later); bad response / error → retry.
                    await pool.execute(
                        "UPDATE symbol_hypotheses SET exclusivity_attempted_at = NOW() "
                        "WHERE id = ANY($1::bigint[])",
                        list(comp),
                    )
                    continue
                # One GLOBALLY-UNIQUE key per group (from the sequence), so groups
                # can be normalised DB-wide without a stale key colliding with a
                # fresh one and without a compatible-bridge resolution splitting an
                # exclusive group (codex).
                key_rows = await pool.fetch(
                    "SELECT nextval('symbol_hypothesis_exclusive_group_seq') AS k "
                    "FROM generate_series(1, $1)",
                    len(partition),
                )
                keys = [r["k"] for r in key_rows]
                assigned = {m: keys[gi]
                            for gi, grp in enumerate(partition) for m in grp}
                # Persist the WHOLE component's assignment in ONE set-based UPDATE
                # (atomic): a per-member loop that failed mid-way would leave a
                # permanently-cached MIXED partition (some members judged with the
                # new keys, others stale) that recompute would never re-run (codex).
                member_ids = list(comp)
                await pool.execute(
                    "UPDATE symbol_hypotheses AS h "
                    "SET exclusive_group = v.grp, exclusivity_judged = TRUE, "
                    "    exclusivity_attempted_at = NOW(), "
                    # Clear the posterior IN THE SAME statement as the re-key: the
                    # old posterior was normalised over the OLD grouping, so once
                    # the keys change it is invalid. Leaving it until the pass-end
                    # renormalisation lets select_discriminating_experiment observe
                    # a bogus distribution (a regrouped set summing to > 1) in the
                    # interim, and a cancellation / later error would persist it
                    # (codex). NULL until this pass recomputes the correct value.
                    "    posterior = NULL "
                    "FROM (SELECT unnest($1::bigint[]) AS id, "
                    "             unnest($2::bigint[]) AS grp) v "
                    "WHERE h.id = v.id",
                    member_ids, [assigned[m] for m in member_ids],
                )
                for m in member_ids:
                    group_of[m] = assigned[m]
            else:
                # Cached partition — reuse each member's stored group key.
                for i in comp:
                    g = spec[i]["exclusive_group"]
                    if g is not None:
                        group_of[i] = int(g)

        # ── Normalise evidence_score within each disjoint exclusive group ──
        # Group DB-WIDE by the globally-unique exclusive_group key: members sharing
        # a key ARE one disjoint exclusive group (the partition guarantees it), so
        # a group survives a compatible bridge resolving and splitting its topical
        # component, and a unique key can't collide across re-partitions (codex).
        keep: dict[int, float] = {}
        groups: dict[int, list[int]] = {}
        for i, g in group_of.items():
            groups.setdefault(g, []).append(i)
        for members in groups.values():
            if len(members) < 2:
                continue  # alone in its exclusive group → no competition
            live = {m: float(spec[m]["evidence_score"] or 0.0) for m in members}
            keep.update(_softmax(live, t))

        # Set the kept distributions; clear every OTHER row that still carries a
        # posterior (resolved rows, singletons, superseded, legacy values).
        have = await pool.fetch(
            "SELECT id FROM symbol_hypotheses WHERE posterior IS NOT NULL")
        clear = [r["id"] for r in have if r["id"] not in keep]
        if clear:
            await pool.execute(
                "UPDATE symbol_hypotheses SET posterior = NULL WHERE id = ANY($1)",
                clear,
            )
        for hid, p in keep.items():
            await pool.execute(
                "UPDATE symbol_hypotheses SET posterior = $2 WHERE id = $1", hid, p)
    except Exception as e:
        log.warning("posterior recompute failed: %s", e)


async def select_discriminating_experiment(pool) -> int | None:
    """Info-gain experiment selection (Slice C): among competing hypothesis sets, pick the
    ONE hypothesis whose verification would most reduce uncertainty.

    Optimal-experiment-design over the A4 posterior: the competing set with the highest
    posterior *entropy* is the least discriminated (closest to uniform), so a test there
    yields the most information; within it, challenging the current front-runner (highest
    posterior) is the highest-value discriminating experiment — confirming it collapses the
    set, refuting it sharply redistributes it.

    Returns the hypothesis id to verify, or None when no genuine competition with posteriors
    exists. Self-gating: posteriors are NULL unless ``HYPOTHESIS_POSTERIOR_ENABLED`` (A4), so
    with that off this always returns None and the caller keeps its default verification.
    Best-effort; never raises.
    """
    try:
        # Group DB-wide by the globally-unique exclusive_group key — the SAME
        # disjoint groups recompute normalised over. Unique keys mean no topology
        # is needed here: members sharing a key are one exclusive group even if a
        # compatible bridge resolved and split their topical component, and two
        # groups can't collide on a key (codex).
        rows = await pool.fetch(
            """
            SELECT id, posterior, exclusive_group
            FROM symbol_hypotheses
            WHERE status = 'speculative'
              AND posterior IS NOT NULL
              AND exclusive_group IS NOT NULL
            """
        )
    except Exception as e:  # noqa: BLE001 — selection is advisory, never a blocker
        log.debug("select_discriminating_experiment query failed: %s", e)
        return None
    if not rows:
        return None

    post: dict[int, float] = {}
    groups: dict[int, list[int]] = {}
    for r in rows:
        post[r["id"]] = float(r["posterior"])
        groups.setdefault(int(r["exclusive_group"]), []).append(r["id"])

    # Score each exclusive group by the Shannon entropy of its members'
    # posteriors; the max-entropy (least-discriminated) group is where a test
    # yields the most information.
    best_group: list[int] | None = None
    best_entropy = -1.0
    for members in groups.values():
        if len(members) < 2:
            continue                              # not a live competition
        entropy = -sum(post[m] * math.log(post[m])
                       for m in members if post[m] > 0.0)
        if entropy > best_entropy:
            best_entropy, best_group = entropy, members

    if best_group is None:
        return None
    # Challenge the front-runner of the least-discriminated group.
    return max(best_group, key=lambda m: post[m])


# ── 0.6.0 Stage F: Competition + supersession ───────────────


async def detect_competitors(
    pool: asyncpg.Pool,
    candidate: "HypothesisCandidate",
    *,
    jaccard_threshold: float | None = None,
    exclude_id: int | None = None,
) -> list[int]:
    """Find existing hypothesis IDs that compete with this candidate.

    Two hypotheses compete when they cover overlapping path_nodes and
    share the same hypothesis_type. Jaccard similarity on the path-
    node sets is the cheap deterministic proxy — anything above the
    threshold is considered a competitor.

    Args:
        exclude_id: Hypothesis ID to exclude from competitor search.
            Used by store_hypotheses after a new row is inserted —
            without this exclusion the just-inserted row matches
            itself with Jaccard 1.0 and gets recorded as its own
            competitor, polluting supersession metadata. (Codex P2,
            0.6.0 final.)

    Returns the list of competing hypothesis IDs (excluding archived
    and superseded ones). Empty list when no competitors.
    """
    if not candidate.path_node_ids:
        return []
    threshold = (jaccard_threshold if jaccard_threshold is not None
                 else config.settings.hypothesis_competition_jaccard)
    candidate_nodes = set(candidate.path_node_ids)
    if not candidate_nodes:
        return []

    try:
        rows = await pool.fetch(
            """
            SELECT id, path_nodes
            FROM symbol_hypotheses
            WHERE hypothesis_type = $1
              AND status NOT IN ('archived', 'superseded', 'unfalsified')
              AND path_nodes IS NOT NULL
              AND id != COALESCE($2, 0)
            ORDER BY created_at DESC
            LIMIT 200
            """,
            candidate.hypothesis_type,
            exclude_id,
        )
    except Exception:
        return []

    competitors: list[int] = []
    for row in rows:
        raw_nodes = row["path_nodes"]
        if raw_nodes is None:
            continue
        if isinstance(raw_nodes, str):
            try:
                other = set(json.loads(raw_nodes))
            except Exception:
                continue
        else:
            other = set(raw_nodes)
        if not other:
            continue
        intersection = candidate_nodes & other
        union = candidate_nodes | other
        if not union:
            continue
        jaccard = len(intersection) / len(union)
        if jaccard >= threshold:
            competitors.append(row["id"])
    return competitors


async def mark_competitors(
    pool: asyncpg.Pool,
    hypothesis_id: int,
    competitor_ids: list[int],
) -> None:
    """Persist the competes_with relationship symmetrically.

    Writes the competitor list to the new row's competes_with column,
    and adds the new row's ID to each competitor's competes_with array.
    Both sides stay symmetric so neither end has to do graph traversal
    to find rivals.
    """
    if not competitor_ids:
        return
    try:
        # New row → competitors
        await pool.execute(
            """
            UPDATE symbol_hypotheses
            SET competes_with = $2::jsonb
            WHERE id = $1
            """,
            hypothesis_id, json.dumps(competitor_ids),
        )
        # Each competitor → new row (merge into existing array).
        # The NOT (NULL @> ...) predicate evaluates to NULL (treated as
        # false in WHERE), so for competitors whose competes_with is
        # still NULL the UPDATE would have been skipped — leaving the
        # relationship one-sided. Codex P2 (0.6.0 final): explicitly
        # allow the NULL case so the first competitor link writes
        # symmetrically.
        for comp_id in competitor_ids:
            await pool.execute(
                """
                UPDATE symbol_hypotheses
                SET competes_with = COALESCE(competes_with, '[]'::jsonb)
                                    || jsonb_build_array($2::bigint)
                WHERE id = $1
                  AND (
                      competes_with IS NULL
                      OR NOT (competes_with @> jsonb_build_array($2::bigint))
                  )
                """,
                comp_id, hypothesis_id,
            )
    except Exception as e:
        log.debug("competitor wiring failed for #%d: %s", hypothesis_id, e)


async def supersede_competitors(
    pool: asyncpg.Pool,
    winning_hypothesis_id: int,
    *,
    vllm_backends: list[str] | None = None,
    vllm_model: str | None = None,
    exclusivity_budget: "_ExclusivityBudget | None" = None,
) -> int:
    """When a hypothesis is grounded, mark its competitors superseded.

    The winning hypothesis's competes_with list is the supersession
    set. Competitors get status='superseded', superseded_by=winner's
    id, and an evaluated_at timestamp. Returns the count of
    superseded rows.

    T014: competition is detected from path-node overlap + same type, which also
    catches COMPATIBLE claims over the same nodes ("A improves B's speed" vs "A
    improves B's reliability"). Those are not alternatives — superseding one
    silently deleted the other true claim. So (when
    hypothesis_supersession_requires_exclusivity, default on) supersede ONLY the
    competitors an LLM judges MUTUALLY EXCLUSIVE with the winner. Without a
    positive exclusivity verdict (LLM disabled / unavailable / errored) the
    fallback is CONSERVATIVE — supersede nothing — so a compatible claim is never
    destroyed blindly. Set the flag off to restore the pre-T014 supersede-all.

    Superseded hypotheses do NOT get LTD on their path edges — we
    don't know they're wrong, they just lost to a better explanation.
    They're filtered out of hit_rate denominators in Stage B's
    hypothesis_stats.
    """
    try:
        row = await pool.fetchrow(
            "SELECT description, competes_with FROM symbol_hypotheses WHERE id = $1",
            winning_hypothesis_id,
        )
    except Exception:
        return 0
    if not row or not row["competes_with"]:
        return 0
    raw = row["competes_with"]
    if isinstance(raw, str):
        try:
            competitor_ids = json.loads(raw)
        except Exception:
            return 0
    else:
        competitor_ids = raw
    if not competitor_ids:
        return 0

    # Only speculative competitors are supersedable; fetch their claims for the
    # exclusivity judgement.
    try:
        comp_rows = await pool.fetch(
            "SELECT id, description FROM symbol_hypotheses "
            "WHERE id = ANY($1::bigint[]) AND status = 'speculative'",
            list(competitor_ids),
        )
    except Exception:
        return 0
    if not comp_rows:
        return 0

    to_supersede = [r["id"] for r in comp_rows]
    if config.settings.hypothesis_supersession_requires_exclusivity:
        # T014: destroy only genuine alternatives. `None` (no LLM / error) and
        # an empty verdict both leave `exclusive` falsy → supersede nothing.
        backends = vllm_backends or config.settings.vllm_backends
        model = vllm_model or config.settings.vllm_model
        exclusive = None
        complete = False
        if backends and model:
            # Supersession supersedes only confirmed-exclusive competitors
            # (a partial judgment is conservative; the rest re-judge later).
            exclusive, _complete = await _llm_judge_exclusivity(
                list(backends), model, row["description"],
                [{"id": r["id"], "description": r["description"]} for r in comp_rows],
                budget=exclusivity_budget,
            )
        to_supersede = [cid for cid in to_supersede
                        if exclusive and cid in exclusive]
    if not to_supersede:
        return 0

    try:
        # RETURNING gives the ids this UPDATE actually moved. Passing the whole
        # competes_with list to the ledger instead would also match competitors
        # superseded in an EARLIER cycle by a DIFFERENT winner (they are already
        # status='superseded'), restamping their decided_at and misattributing
        # them to this winner.
        moved = await pool.fetch(
            """
            UPDATE symbol_hypotheses
            SET status = 'superseded',
                superseded_by = $1,
                evaluated_at = NOW()
            WHERE id = ANY($2::bigint[])
              AND status = 'speculative'
            RETURNING id
            """,
            winning_hypothesis_id, list(to_supersede),
        )
    except Exception as e:
        log.debug("supersession update failed for winner #%d: %s",
                  winning_hypothesis_id, e)
        return 0
    try:
        moved_ids = [r["id"] for r in moved]
    except Exception:  # noqa: BLE001 — defensive against a fake/legacy pool
        # The UPDATE already COMMITTED, so returning 0 here would understate a
        # real supersession and cost the caller its drive relief and posterior
        # renormalisation. Fall back to the row count we can still observe.
        log.debug("supersession RETURNING unreadable for winner #%d",
                  winning_hypothesis_id)
        moved_ids = []
        try:
            count = len(moved)
        except Exception:  # noqa: BLE001
            count = 0
        return count
    count = len(moved_ids)
    if count:
        # Phase 0: superseded is terminal too, and shares the 14d TTL with
        # disputed. Ledger it so the shape of belief revision survives
        # retention. One set-based write; never fails the supersession.
        await record_verdicts_bulk(pool, moved_ids, "superseded")
        log.info(
            "Supersession: #%d won, %d competitors marked superseded",
            winning_hypothesis_id, count,
        )
    return count
