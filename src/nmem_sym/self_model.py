"""
Cognitive self-model — the system observes its own behavior and builds
a persistent capability model.

Like Lipson's robot arm observing its own movements to build a kinematic
self-model, this module observes cognitive behavior (activation patterns,
prediction outcomes, knowledge coverage) and builds self-knowledge that
lives in the same symbol graph alongside world-knowledge.

Self-model nodes use the same activation, plasticity, and dreamstate
infrastructure as everything else. Old self-assessments fade naturally
via salience decay but remain queryable — like human memories of past
selves. "I used to struggle with writing" persists alongside "I'm good
at writing now."

One fixed level of meta-cognition: the observer observes the system,
but nothing observes the observer.

Opt-in: NMEM_SYM_SELF_MODEL_ENABLED=1 (default off).
"""
import re
import json
import logging
import time
from datetime import datetime, timezone
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import asyncpg

from nmem_sym import config
from nmem_sym.graph import upsert_node, normalize_label
from nmem_sym.viz_events import viz_emit
from nmem_sym.drive_events import drive_emit

if TYPE_CHECKING:
    from nmem_sym.api import SymbolGraph
    from nmem_sym.bridge import SymbolBridge
    from nmem_sym.drives import DriveAccumulator

log = logging.getLogger(__name__)

SNAPSHOTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS self_model_snapshots (
    id              BIGSERIAL PRIMARY KEY,
    snapshot_data   JSONB NOT NULL,
    capabilities    JSONB NOT NULL DEFAULT '[]',
    limitations     JSONB NOT NULL DEFAULT '[]',
    observations    JSONB NOT NULL DEFAULT '[]',
    created_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_self_snapshots_created
    ON self_model_snapshots (created_at DESC);
-- Owner scoping (parallels symbol_episodes.owner_agent): which agent this self-model snapshot belongs
-- to, so the agent-facing memory_self_model_evolution read can scope EXACTLY to its own history and
-- never disclose a peer's self-model on a shared graph. Nullable + additive; populated at write
-- (SelfModelPlugin._observe). Legacy pre-column rows stay NULL and are invisible to the owner-scoped
-- read (safe) — a single-agent DB may backfill them by hand since all its snapshots are its own.
ALTER TABLE self_model_snapshots ADD COLUMN IF NOT EXISTS owner_agent TEXT;
CREATE INDEX IF NOT EXISTS idx_self_snapshots_owner_created
    ON self_model_snapshots (owner_agent, created_at DESC);
"""

# Self-model node type prefixes (all live in symbol_nodes)
SELF_NODE_TYPES = frozenset({
    'self_observation',   # freeform, unclassified introspection
    'self_capability',    # domain-level strength assessment
    'self_limitation',    # domain-level weakness assessment
    'self_trend',         # directional change over time
    'self_coverage',      # knowledge density assessment
})


# ── Structural identity for self-model nodes ────────────────────────────
#
# A self-assessment's IDENTITY is the QUESTION it answers — (kind, subject) —
# not the sentence that answers it.
#
# `symbol_nodes` is content-addressed: `UNIQUE (normalized_label, node_type)
# WHERE NOT archived`. For world nodes that is exactly right — two mentions of
# "pasta sauce" ARE the same concept, and the label is the thing. For
# self-assessments it is exactly wrong: the label is a RENDERING of identity plus
# CURRENT EVIDENCE, and evidence changes constantly. Deriving `normalized_label`
# from that rendering made every evidence update an identity change, which is the
# entire fragmentation class we have been chasing:
#
#   * a metric in the label minted a row per snapshot (11 orphans at
#     groundedness 1 beside one canonical row at 11);
#   * the causal enrichment appended " BECAUSE: …" and orphaned the very row it
#     was enriching, repeatedly — the worst label carried 24 clauses;
#   * a cluster's prose label became an assessment's `domain`, minting one
#     capability and one coverage row PER GOAL ID.
#
# Nothing here required a schema change: `label` and `normalized_label` are
# already separate columns, and no reader surfaces a self node's
# `normalized_label` (verified across the repo). So self nodes put a DECLARED key
# in `normalized_label` and keep the prose in `label`. Existing rows are re-keyed
# by migration 035, which merges the rows that were only ever one assessment.
#
# THE KIND IS THE QUESTION, NEVER THE ANSWER. "often wrong" and "reliable" are
# two answers to `prediction_accuracy`; "dense" and "sparse" are two answers to
# `coverage`. Splitting those into separate kinds would mean a domain flipping
# its answer orphans the old row — the same bug in miniature.
SELF_IDENTITY_PREFIX = 'self:'


# The two ways `derive_assessments` picks a subject. They are DIFFERENT SUBJECTS
# even when the text matches, and a review demonstrated the collision: 100 nodes
# of type `concept` yield "dense knowledge about concept" from the type path, a
# five-node cluster labelled "concept" yields "sparse coverage of concept" from
# the cluster path, and without a discriminator the second silently overwrites the
# first. Before the refactor their differing prose kept them apart by accident.
SCOPE_TYPE = 'type'        # subject is a world node_type: entity, concept, event…
SCOPE_CLUSTER = 'cluster'  # subject is a concept-cluster label
SCOPE_AGENT = 'agent'      # no subject — about the agent as a whole


def self_identity(kind: str, subject: str = '', scope: str = '') -> str:
    """The `normalized_label` a self node is keyed by.

    `kind` is the question being answered. `scope` says what KIND OF THING the
    subject is, because the same text can name a world node_type or a concept
    cluster and those are not the same subject. `subject` is normalized with the
    same function world nodes use, so "Entity" and "entity" agree.
    """
    if not kind:
        raise ValueError("a self node must declare a kind")
    if not subject:
        return f"{SELF_IDENTITY_PREFIX}{kind}:{SCOPE_AGENT}"
    if scope not in (SCOPE_TYPE, SCOPE_CLUSTER):
        raise ValueError(
            f"a subject needs a scope ({SCOPE_TYPE!r} or {SCOPE_CLUSTER!r}); "
            f"got {scope!r} for kind={kind!r} subject={subject!r}")
    return f"{SELF_IDENTITY_PREFIX}{kind}:{scope}:{normalize_label(subject)}"


def is_self_identity(normalized_label: str | None) -> bool:
    """True when a row carries a structural key rather than normalized prose.

    This is what makes the legacy cleanup sound, after three review rounds could
    not make a label-shaped test work: a pre-refactor row is identifiable by
    LACKING a structural key, which no amount of parsing its prose could
    establish.
    """
    return bool(normalized_label) and normalized_label.startswith(SELF_IDENTITY_PREFIX)


@dataclass
class SelfAssessment:
    """A derived self-assessment (capability, limitation, coverage, etc.)."""
    label: str           # RENDERING — free to change, never the identity
    node_type: str       # self_capability | self_limitation | self_coverage
    domain: str          # the node_type from world-knowledge this relates to
    confidence: float    # evidence strength (0-1)
    kind: str = ''       # IDENTITY — the question this answers; see self_identity()
    scope: str = ''      # IDENTITY — what kind of thing `domain` names
    evidence: dict = field(default_factory=dict)  # supporting data
    is_new: bool = False

    def identity(self) -> str:
        return self_identity(self.kind, self.domain, self.scope)


@dataclass
class SelfObservation:
    """A freeform thing the system noticed about itself."""
    label: str           # RENDERING — free to change, never the identity
    related_node_ids: list[int] = field(default_factory=list)  # world-knowledge nodes this relates to
    trigger: str = ''    # what caused this observation
    data: dict = field(default_factory=dict)
    # IDENTITY. Only the observations that record_observations PERSISTS need one;
    # the attention, agent-profile, somatic, concern, reliability and
    # counterfactual producers build SelfObservation objects that are never
    # written to symbol_nodes (they drive pressure and counts), so they leave
    # `kind` empty and record_observations is what enforces it.
    kind: str = ''
    subject: str = ''
    scope: str = ''

    def identity(self) -> str:
        return self_identity(self.kind, self.subject, self.scope)


@dataclass
class SelfObservationStats:
    """Statistics from one self-observation cycle."""
    observations_recorded: int = 0
    observations_promoted: int = 0
    capabilities_derived: int = 0
    limitations_derived: int = 0
    trends_detected: int = 0
    ltp_applied: int = 0
    ltd_applied: int = 0
    snapshot_id: int = 0
    elapsed_ms: float = 0


# ── 0.5.2: Concept-cluster aggregation ─────────────────────────


# ── Goal bookkeeping vs. genuine content ────────────────────────────────
#
# A node label that is ABOUT one specific goal id — "failure of Goal #515",
# "pursued goal #297" — is a transient reference to the agent's own process, not a
# durable domain concept. Clustering them mints a self-assessment PER GOAL ID:
# live in a reference deployment, 8 `self_capability` rows ("I'm good at predicting Goal #334
# failure outcomes", in two phrasings) plus a matching `self_coverage` for each,
# growing without bound as goals accumulate — while the genuinely useful
# assessment from the node_type path ("I'm good at predicting entity outcomes",
# groundedness 9) sat among them undifferentiated.
#
# SELF_NODE_TYPES cannot catch these: the source nodes are typed `event` and
# `concept`. `extract._SELF_REF_RE` filters bare "goal #N" / "pursuit of goal #N"
# at extraction but is anchored, so it misses "failure of Goal #515".
#
# WHY THIS IS ANCHORED, AND WHAT IT THEREFORE MISSES. The first version was the
# bare substring `goal\s*#\s*[0-9]+`, which also matches real world knowledge:
# "UN Sustainable Development Goal #3" is content, and "subgoal #7" matches
# because there is no left word boundary. Excluding those would silently drop
# genuine domain nodes out of competence and coverage assessment — a worse
# failure than the one being fixed, and an invisible one.
#
# These labels are NOT template-generated: they are LLM extraction output from the
# agent's own pursuit journal, which is why two phrasings of the same assessment
# appeared. So no pattern read off this codebase can be complete, and an
# unanchored one cannot be safe. This anchors to a frame whitelist, which
# deliberately errs toward UNDER-exclusion: an unseen phrasing keeps generating a
# goal-keyed assessment, and `stats['introspection']['duplication']` is the net
# that makes it visible rather than silent. The real discriminator is PROVENANCE
# — these nodes come from the agent's own journal via LTM — and that is the
# subject of the plan's root cause #2, not of this pattern.
#
# Excluded from CLUSTERING only. The nodes stay in the graph for everything else.
_GOAL_BOOKKEEPING_SQL = (
    r'^(?:the\s+)?'
    r'(?:(?:predicting|expecting|forecasting)\s+)?'
    r'(?:(?:failure|fulfillment|success|completion|abandonment|pursuit|pursued'
    r'|progress|outcome)\s+(?:of\s+)?)?'
    r'goal\s*#\s*[0-9]+'
    r'(?:\s+(?:failure|fulfillment|success|completion|abandonment|progress'
    r'|outcome|outcomes))?$'
)


_GOAL_BOOKKEEPING_RE = re.compile(_GOAL_BOOKKEEPING_SQL, re.IGNORECASE)


# ── Legacy metric-bearing self-node labels ──────────────────────────────
#
# Labels used to inline a moving metric, which changed `normalized_label` — half
# the upsert key — so each snapshot minted a row instead of deepening one. Both
# the retention sweep (`dreamstate.run_retention`) and the duplication metric
# below need to know what the CURRENT label for such a row would be, so the
# mapping lives here once, beside the writers it mirrors.
#
# Every entry below is read off this module's git history (the pre-`fcc4417`
# templates), not guessed.
# The self-node types the introspection metric measures. `self_coverage` is in
# scope because the goal-keyed fragmentation minted one coverage row per goal id
# as well as one capability; measuring capability alone hid half of it.
ASSESSMENT_NODE_TYPES = (
    'self_capability', 'self_limitation', 'self_trend',
    'self_coverage', 'self_observation',
)


# One definition of "eligible to be clustered", applied at EVERY point that
# counts or limits candidates. Applying it only inside cluster_concept_nodes was
# not enough: the fallback selects the top-N most grounded FIRST, so ineligible
# rows consumed the budget and eligible content below the cutoff never entered
# clustering; and the resolved-outcome threshold was evaluated before exclusion,
# so enough ineligible outcomes could select that branch and suppress the
# fallback whose input was then emptied.
#
# Goal bookkeeping is NOT excluded here, deliberately. Excluding a node from
# CLUSTERING removes it from the cluster's prediction statistics, and a review
# showed that changes the assessment's CONCLUSION rather than merely suppressing
# one: a cluster with 5 confirmed ordinary outcomes and 15 refuted goal-shaped
# ones reads 5/20 = 0.25 (a limitation) with them and 5/5 = 1.0 (a capability)
# without. A pattern that cannot prove a label is internal bookkeeping must not
# be allowed to flip a verdict. The actual defect — a goal label becoming an
# assessment's DOMAIN — is fixed where the domain is chosen instead.
def _cluster_eligible_sql(types_param: str) -> str:
    return (f"NOT archived AND embedding IS NOT NULL\n"
            f"              AND node_type <> ALL({types_param}::text[])")


# Bounded for safety. scipy's hierarchical clustering allocates an n×n distance
# matrix; this is plenty of headroom for self-model workloads but stops a runaway
# prediction set from OOM-ing the host. Module-level so a test can lower it: the
# over-ceiling branch is a SEPARATE query, and a review found that a test suite
# which never enters it accepts a broken parameter index there.
CLUSTER_HARD_CEILING = 2000


async def cluster_concept_nodes(
    pool: asyncpg.Pool,
    node_ids: list[int],
    cutoff: float | None = None,
    min_cluster_size: int | None = None,
) -> list[dict]:
    """Group nodes by embedding via scipy hierarchical agglomerative clustering.

    Returns one dict per cluster whose size is at least
    `min_cluster_size`. Each dict shape:

        {
            "node_ids": [int, ...],
            "label":    "<most-grounded node label>",
            "size":     N,
            "avg_groundedness": F,
        }

    Singleton (or near-singleton) clusters are dropped — they reproduce
    the per-node self-assessments the node-type aggregation path already
    covers. Empty input returns []. Failures (missing embeddings,
    degenerate similarity matrix) return [].

    Cost: O(n²) memory and time from the linkage matrix. We bound input
    by CLUSTER_HARD_CEILING below; typical resolved-prediction sets are <1000
    nodes which is well under any practical limit.
    """

    cutoff = cutoff if cutoff is not None else config.settings.self_model_cluster_cutoff
    min_size = (
        min_cluster_size if min_cluster_size is not None
        else config.settings.self_model_cluster_min_size
    )

    if not node_ids:
        return []
    # Two exclusions, same principle — a cluster label becomes a self-assessment's
    # domain, so anything self-referential clustered here comes back as an
    # assessment ABOUT the agent's own bookkeeping.
    #
    # Exclude the agent's OWN self-model nodes (SELF_NODE_TYPES) from clustering: a self_coverage
    # node labelled "I have sparse coverage of X" must never be re-clustered, or derive_assessments
    # reuses that label as a concept and mints "coverage of [coverage of X]" — an unbounded
    # self-referential regress. Only WORLD nodes (entity/concept/…) are clustered; genuine inward
    # curiosity (coverage of real domain topics) is still produced from those.
    if len(node_ids) > CLUSTER_HARD_CEILING:
        # Take the most-grounded ELIGIBLE nodes; they tend to be the
        # corpus-anchoring concepts we most want to cluster. Eligibility is
        # inside the LIMIT, not applied to its result, or ineligible rows spend
        # the budget.
        rows = await pool.fetch(
            f"""
            SELECT id, label, embedding, groundedness FROM symbol_nodes
            WHERE id = ANY($1) AND {_cluster_eligible_sql('$3')}
            ORDER BY groundedness DESC
            LIMIT $2
            """,
            node_ids, CLUSTER_HARD_CEILING, list(SELF_NODE_TYPES),
        )
    else:
        rows = await pool.fetch(
            f"""
            SELECT id, label, embedding, groundedness FROM symbol_nodes
            WHERE id = ANY($1) AND {_cluster_eligible_sql('$2')}
            """,
            node_ids, list(SELF_NODE_TYPES),
        )

    if len(rows) < min_size:
        return []

    # Lazy-import the science stack so plain extract/healthcheck paths
    # don't pull in numpy + scipy.
    try:
        import numpy as np
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import pdist
    except ImportError:
        log.warning(
            "cluster_concept_nodes: scipy / numpy not installed — "
            "skipping concept-cluster aggregation"
        )
        return []

    # asyncpg returns pgvector embeddings as strings like "[0.1,0.2,...]".
    # Parse defensively so a single bad row doesn't take the batch down.
    parsed = []
    for row in rows:
        raw = row["embedding"]
        try:
            if isinstance(raw, str):
                vec = json.loads(raw)
            elif hasattr(raw, "tolist"):
                vec = raw.tolist()
            else:
                vec = list(raw)
            parsed.append((row["id"], row["label"], int(row["groundedness"]),
                           np.asarray(vec, dtype=np.float32)))
        except Exception:
            continue

    if len(parsed) < min_size:
        return []

    matrix = np.vstack([p[3] for p in parsed])
    # Cosine distance via pdist matches the rest of the codebase's
    # similarity model (sentence-transformers + pgvector cosine).
    try:
        dist = pdist(matrix, metric="cosine")
        link = linkage(dist, method="average")
        labels = fcluster(link, t=cutoff, criterion="distance")
    except Exception as e:
        log.warning("cluster_concept_nodes: clustering failed (%s) — skipping", e)
        return []

    # Group nodes by cluster label
    groups: dict[int, list[tuple[int, str, int]]] = {}
    for cluster_id, (nid, label, grounded, _) in zip(labels, parsed):
        groups.setdefault(int(cluster_id), []).append((nid, label, grounded))

    clusters: list[dict] = []
    for members in groups.values():
        if len(members) < min_size:
            continue
        # Cluster label = the most-grounded node's label. We also carry
        # its node id as `central_node_id` so derive_assessments can
        # link self-assessment nodes back to the actual concept node
        # without having to re-resolve by label (which would fail when
        # the cluster label collides with another node_type's central
        # node, and which is in any case more fragile than an id).
        # Caught by codex peer review (0.5.2 P2).
        members_sorted = sorted(members, key=lambda m: m[2], reverse=True)
        # The cluster's label becomes a self-assessment's DOMAIN, so it must not
        # be goal bookkeeping — that is what minted one capability and one
        # coverage row PER GOAL ID. Pick the most-grounded member whose label is
        # not bookkeeping; if the whole cluster is bookkeeping there is no domain
        # to assess and the cluster is dropped.
        #
        # Done HERE rather than by excluding those nodes from clustering, because
        # exclusion also removes them from the cluster's prediction statistics and
        # can flip a limitation into a capability. Membership is untouched.
        representative = next(
            (m for m in members_sorted if not _GOAL_BOOKKEEPING_RE.match(m[1])),
            None,
        )
        if representative is None:
            continue
        central_node_id, cluster_label, _ = representative
        clusters.append({
            "node_ids": [m[0] for m in members],
            "label": cluster_label,
            "central_node_id": int(central_node_id),
            "size": len(members),
            "avg_groundedness": round(sum(m[2] for m in members) / len(members), 2),
        })

    # Sort largest cluster first so consumers prioritise the heavy concepts.
    clusters.sort(key=lambda c: c["size"], reverse=True)
    return clusters


async def _concept_cluster_accuracy(
    pool: asyncpg.Pool, clusters: list[dict],
) -> list[dict]:
    """Aggregate resolved-prediction outcomes per concept cluster.

    For each cluster, returns the cluster dict augmented with
    confirmed / refuted / expired / total / accuracy fields. Clusters
    with no resolved predictions are still returned (total=0) so the
    self-model can surface them as coverage data.
    """
    enriched: list[dict] = []
    for cluster in clusters:
        try:
            row = await pool.fetchrow(
                """
                SELECT
                    COUNT(*) FILTER (WHERE status = 'confirmed') AS confirmed,
                    COUNT(*) FILTER (WHERE status = 'refuted')   AS refuted,
                    COUNT(*) FILTER (WHERE status = 'expired')   AS expired,
                    COUNT(*) FILTER (WHERE status IN ('confirmed','refuted','expired')) AS total
                FROM symbol_predictions
                WHERE outcome_node_id = ANY($1)
                """,
                cluster["node_ids"],
            )
        except Exception:
            row = None

        confirmed = (row["confirmed"] if row else 0) or 0
        refuted = (row["refuted"] if row else 0) or 0
        expired = (row["expired"] if row else 0) or 0
        total = (row["total"] if row else 0) or 0
        accuracy = round(confirmed / max(total, 1), 3)

        enriched.append({
            **cluster,
            "confirmed": confirmed,
            "refuted": refuted,
            "expired": expired,
            "total": total,
            "accuracy": accuracy,
        })
    return enriched


# ── Stats collection ──────────────────────────────────────────


async def collect_stats(pool: asyncpg.Pool, bridge_stats: Any = None) -> dict:
    """Gather all observation data from the system.

    This is the input to self-observation — raw metrics from every subsystem.
    """
    stats: dict[str, Any] = {}

    # Graph stats
    node_count = await pool.fetchval("SELECT count(*) FROM symbol_nodes WHERE NOT archived")
    edge_count = await pool.fetchval("SELECT count(*) FROM symbol_edges")
    archived = await pool.fetchval("SELECT count(*) FROM symbol_nodes WHERE archived")
    stats['graph'] = {'nodes': node_count, 'edges': edge_count, 'archived': archived}

    # Node type distribution
    type_rows = await pool.fetch("""
        SELECT node_type, count(*) AS cnt
        FROM symbol_nodes WHERE NOT archived
        GROUP BY node_type
        ORDER BY cnt DESC
    """)
    stats['node_types'] = {r['node_type']: r['cnt'] for r in type_rows}

    # Plasticity stats
    myelinated = await pool.fetchval("SELECT count(*) FROM symbol_edges WHERE myelinated")
    avg_ltp = await pool.fetchval("SELECT COALESCE(avg(ltp_score), 0) FROM symbol_edges")
    avg_ltd = await pool.fetchval("SELECT COALESCE(avg(ltd_score), 0) FROM symbol_edges")
    hebbian = await pool.fetchval("SELECT count(*) FROM symbol_edges WHERE edge_type = 'co_activates'")
    stats['plasticity'] = {
        'myelinated': myelinated,
        'avg_ltp': round(float(avg_ltp), 4),
        'avg_ltd': round(float(avg_ltd), 4),
        'hebbian_shortcuts': hebbian,
    }

    # Hypothesis stats — DELEGATED, not recomputed.
    #
    # This used to be a second, hand-maintained copy of hypothesis_stats()'s
    # arithmetic, and it is the copy the appraiser actually consumes
    # (collect_stats -> self_model_snapshot -> interoception.signals
    # ['hypothesis_hit_rate'] -> appraisal 'track_record'). The two drifted
    # exactly as duplicated logic always does: the 0.5.5 gradable-subset fix
    # landed in the public helper and was missed here, so the appraiser read a
    # different number from every operator-facing surface for a whole release.
    #
    # Phase 0 collapses them onto one implementation. The public helper is the
    # single source of truth; this block only reshapes its output to the key
    # names collect_stats' consumers already expect. Any future metric change
    # is now written once.
    #
    # Fail-open: a metrics failure must never break snapshot collection, so a
    # broken helper degrades to an empty block rather than raising.
    try:
        from nmem_sym.hypothesis import hypothesis_stats
        _hyp = await hypothesis_stats(pool)
        _gradable = _hyp.get('gradable', 0)
        stats['hypotheses'] = {
            'by_status': _hyp.get('by_status', {}),
            'total': _hyp.get('total', 0),
            'gradable': _gradable,
            'grounded_gradable': _hyp.get('grounded_gradable', 0),
            # Phase 0: carried through so a self-observation can be raised on
            # a loop that is confirming itself (see F18) rather than learning.
            'self_confirmed_rate': _hyp.get('self_confirmed_rate'),
            'refutation_rate': _hyp.get('refutation_rate'),
            'ledger_refutation_rate': _hyp.get('ledger_refutation_rate'),
            'unfalsifiable_rate': _hyp.get('unfalsifiable_rate'),
            'self_model_endpoint_rate': _hyp.get('self_model_endpoint_rate'),
        }
        # Publish hit_rate ONLY over a non-empty gradable population. With zero
        # gradable hypotheses the ratio is 0/0 → reported as 0, and now that
        # interoception consumes it (T001) that evidence-free 0 would replace the
        # neutral 0.2 prior and depress valence for an empty graph. Both live
        # consumers already handle an absent key: interoception falls back to 0.2,
        # and the degradation trend below skips when 'hit_rate' not in the block.
        if _gradable > 0:
            stats['hypotheses']['hit_rate'] = _hyp.get('hit_rate', 0)
    except Exception as e:  # noqa: BLE001 — snapshot collection must not fail
        log.warning("collect_stats: hypothesis stats unavailable: %s", e)
        # Deliberately NO 'hit_rate' key, and an explicit unavailable flag.
        #
        # The first cut filled in hit_rate=0 to keep the shape stable. That
        # turned a metrics OUTAGE into a claim: interoception read 0 as a
        # catastrophic track record, and detect_self_observations() below
        # compared it against the previous snapshot, decided the rate had
        # collapsed, and PERSISTED a "My hypothesis hit rate dropped from
        # X% to 0%" self_observation node plus the valence that rides with it.
        # A failed query would have manufactured a durable belief about the
        # self — an observability-only change writing cognition, which is the
        # one thing this whole slice must not do.
        #
        # Omitting the key lets interoception fall back to its documented
        # neutral default (0.2) instead of a fabricated extreme, and the flag
        # makes the outage legible rather than silent.
        stats['hypotheses'] = {
            'by_status': {}, 'total': 0, 'gradable': 0,
            'grounded_gradable': 0, 'stats_unavailable': True,
        }

    # Procedural competence (T002) — the third self-model stat interoception
    # caches. procedure_stats emits `match_rate` (Σsuccess/Σtrial over tried
    # active procedures) ONLY when there is measured evidence; with no trials
    # the key is absent and interoception falls back to its documented 0.0.
    # Fail-open, mirroring the hypothesis/prediction blocks: a metrics failure
    # (or a deployment without the procedures table) degrades to an empty block,
    # never a raise and never a fabricated competence claim.
    try:
        from nmem_sym.procedural import procedure_stats
        stats['procedures'] = await procedure_stats(pool)
    except Exception as e:  # noqa: BLE001 — snapshot collection must not fail
        log.warning("collect_stats: procedure stats unavailable: %s", e)
        stats['procedures'] = {
            'by_status': {}, 'total': 0, 'myelinated': 0, 'stats_unavailable': True,
        }

    # ── Introspection QUALITY, not just volume ──
    #
    # Every metric this subsystem had counted self-nodes. A genuine insight and
    # twelve near-copies of it were therefore indistinguishable, which is exactly
    # how the label-identity defect survived: node counts went UP while the signal
    # got harder to read. These separate the two.
    #
    # `duplication` is rows per distinct assessment — 1.0 is healthy, and a reference
    # deployment measured 12 self_limitation rows for ONE assessment before the fix.
    # `evidenced` is the share carrying current evidence in metadata, which is what
    # makes an assessment mechanistic rather than a bare claim. `reobserved` is the
    # share with groundedness > 1: proof the dedup is actually firing, since a
    # stable identity is the only way an assessment can deepen.
    try:
        # THERE IS NO LONGER A DUPLICATION RATIO, and the reason matters.
        #
        # I replaced the stem heuristic with `COUNT(DISTINCT normalized_label)`
        # and called it exact. A review showed it is not exact, it is VACUOUS:
        # `idx_symbol_nodes_unique_active` already makes (normalized_label,
        # node_type) unique among LIVE rows, so the ratio is 1.0 for any nonempty
        # set no matter what is wrong. It would read 1.0 beside legacy rows,
        # beside contradictory verdicts, beside any number of goal-derived keys.
        # A metric that cannot report a problem is worse than none — the same
        # mistake as the 1.00 that started this workstream, reached from the
        # opposite direction.
        #
        # Storage-level fragmentation is now impossible BY CONSTRUCTION, so there
        # is nothing left to measure there. What remains measurable is what the
        # key cannot prevent:
        #
        #   legacy         — rows still carrying a prose key, i.e. the back-fill
        #                    could not recover their subject. Migration backlog.
        #   contradictions — one question with two live answers. capability and
        #                    limitation share a key and differ only by node_type,
        #                    so the unique index cannot stop them coexisting, and
        #                    the agent was found asserting both halves at once.
        q = await pool.fetchrow("""
            SELECT
                COUNT(*)                                                    AS rows,
                COUNT(*) FILTER (WHERE metadata ? 'because')                AS evidenced,
                COUNT(*) FILTER (WHERE groundedness > 1)                     AS reobserved,
                COUNT(*) FILTER (WHERE normalized_label NOT LIKE 'self:%')   AS legacy,
                (SELECT COUNT(*) FROM (
                    SELECT normalized_label
                    FROM symbol_nodes
                    WHERE NOT archived
                      AND node_type IN ('self_capability', 'self_limitation')
                    GROUP BY normalized_label
                    HAVING COUNT(DISTINCT node_type) > 1
                 ) c)                                                       AS contradictions
            FROM symbol_nodes
            WHERE node_type = ANY($1::text[])
              AND NOT archived
        """, list(ASSESSMENT_NODE_TYPES))
        rows = (q['rows'] or 0) if q else 0
        stats['introspection'] = {
            'assessments': rows,
            'evidenced_share': round((q['evidenced'] or 0) / rows, 3) if rows else None,
            'reobserved_share': round((q['reobserved'] or 0) / rows, 3) if rows else None,
            # Migration backlog. Retired by an operator, not a sweep — see
            # docs/runbooks/retire-legacy-self-labels.md.
            'legacy': (q['legacy'] or 0) if q else 0,
            # Should be 0. Anything else means the agent holds two live answers to
            # one question about itself, both reaching its prompt and its seeds.
            'contradictions': (q['contradictions'] or 0) if q else 0,
        }
    except Exception as e:  # noqa: BLE001 — a metric must never break the snapshot
        log.warning("collect_stats: introspection quality unavailable: %s", e)
        stats['introspection'] = {'unavailable': True}

    # Prediction stats (if table exists)
    try:
        pred_rows = await pool.fetch("""
            SELECT status, count(*) AS cnt
            FROM symbol_predictions
            GROUP BY status
        """)
        pred_by_status = {r['status']: r['cnt'] for r in pred_rows}
        confirmed = pred_by_status.get('confirmed', 0)
        refuted = pred_by_status.get('refuted', 0)
        total_resolved = confirmed + refuted
        stats['predictions'] = {
            'by_status': pred_by_status,
            'total_resolved': total_resolved,
        }
        # Publish a numeric accuracy ONLY when there is measured evidence.
        # With zero resolved predictions the accuracy is not 0% — it is unknown,
        # and now that interoception consumes this block (T001) a hard 0 would
        # read as a catastrophic track record on an empty graph, dragging valence
        # down for a metrics artefact. Omitting the key lets consumers fall back
        # to their neutral default (interoception → 0.5) — the same discipline the
        # hypothesis block above applies to hit_rate.
        if total_resolved > 0:
            stats['predictions']['accuracy'] = round(confirmed / total_resolved, 3)

        # Per-domain prediction accuracy
        domain_rows = await pool.fetch("""
            SELECT n.node_type AS domain,
                   COUNT(*) FILTER (WHERE p.status = 'confirmed') AS confirmed,
                   COUNT(*) FILTER (WHERE p.status = 'refuted') AS refuted,
                   COUNT(*) FILTER (WHERE p.status = 'expired') AS expired,
                   COUNT(*) AS total
            FROM symbol_predictions p
            JOIN symbol_nodes n ON n.id = p.outcome_node_id
            WHERE p.status IN ('confirmed', 'refuted', 'expired')
            GROUP BY n.node_type
            HAVING COUNT(*) >= $1
        """, config.settings.self_model_min_evidence)
        # Phase E (reality-test): accuracy over RESOLVED predictions (confirmed+refuted), excluding
        # `expired` (a prediction never verified is NO signal, not a failure) — matching the overall
        # predictions.accuracy above, which already excludes expired. The legacy denominator
        # confirmed/total (incl. expired) understated accuracy and manufactured false "often wrong"
        # beliefs from unverified predictions. Flag-gated: OFF keeps the legacy denominator (byte-
        # identical); a domain with no RESOLVED evidence omits `accuracy` (consumers fall back to
        # neutral) rather than reading 0%, same discipline as the overall block.
        _honest = config.settings.self_model_reality_test_enabled
        _dom: dict = {}
        for r in domain_rows:
            resolved = r['confirmed'] + r['refuted']
            if _honest and resolved == 0:
                # no RESOLVED evidence → accuracy is unknown, not 0%; omit the domain entirely so no
                # consumer reads a false 0% (same discipline as the overall predictions.accuracy block).
                continue
            entry = {
                'confirmed': r['confirmed'], 'refuted': r['refuted'],
                'expired': r['expired'], 'total': r['total'],
                'accuracy': round(r['confirmed'] / (resolved if _honest else max(r['total'], 1)), 3),
            }
            _dom[r['domain']] = entry
        stats['domain_accuracy'] = _dom
    except Exception:
        # A metrics OUTAGE must not masquerade as measured prediction failure:
        # omit 'accuracy' (interoception falls back to its neutral 0.5) and flag
        # the outage, mirroring the hypothesis block's stats_unavailable handling.
        stats['predictions'] = {
            'by_status': {}, 'total_resolved': 0, 'stats_unavailable': True,
        }
        stats['domain_accuracy'] = {}

    # 0.5.2: concept-cluster aggregation alongside the existing
    # node_type-keyed `domain_accuracy`. Bucket the same set of
    # resolved-prediction outcome nodes by embedding cluster instead
    # of by node_type, then compute per-cluster accuracy. The result
    # is what feeds derive_assessments' second loop and ultimately
    # produces the domain-meaningful capability labels.
    #
    # 0.5.5 fallback: deployment artefact data showed that production
    # graphs commonly have predictions stored but never resolved
    # (host doesn't call confirm/refute_prediction yet). In that case
    # the primary source is empty and concept_clusters stays []
    # forever — every cluster-using assessment becomes a no-op.
    # Fall back to clustering the top-N most-grounded nodes when the
    # primary source is too sparse, so coverage-density assessments
    # still produce domain-meaningful labels.
    stats['concept_clusters'] = []
    stats['concept_cluster_source'] = None
    if config.settings.self_model_concept_clusters:
        try:
            # Joined to symbol_nodes so the threshold below counts only nodes
            # that can ACTUALLY be clustered. Counting raw outcome ids let enough
            # ineligible ones select this branch and suppress the fallback, whose
            # input cluster_concept_nodes then emptied.
            outcome_rows = await pool.fetch(
                f"""
                SELECT DISTINCT p.outcome_node_id AS id
                FROM symbol_predictions p
                JOIN symbol_nodes n ON n.id = p.outcome_node_id
                WHERE p.status IN ('confirmed', 'refuted', 'expired')
                  AND p.outcome_node_id IS NOT NULL
                  AND {_cluster_eligible_sql('$1')}
                """,
                list(SELF_NODE_TYPES),
            )
            outcome_ids = [r['id'] for r in outcome_rows]
            cluster_source_ids: list[int] = []
            cluster_source = ''
            if len(outcome_ids) >= config.settings.self_model_cluster_min_outcome_nodes:
                cluster_source_ids = outcome_ids
                cluster_source = 'resolved_predictions'
            else:
                # Fallback path: top-N most-grounded nodes
                # Excludes self_* nodes. This orders by groundedness, and the
                # identity fix means a self-assessment's groundedness now climbs
                # on EVERY cycle (that is the point: it counts re-observations).
                # Without this filter the self-model would progressively crowd out
                # the world nodes that cluster_concept_nodes then needs — and
                # cluster_concept_nodes excludes SELF_NODE_TYPES itself, so the
                # clusters would simply empty out. Mirrors the exclusions already
                # in place there and in dreamstate hole-detection.
                fallback_rows = await pool.fetch(
                    f"""
                    SELECT id FROM symbol_nodes
                    WHERE {_cluster_eligible_sql('$2')}
                    ORDER BY groundedness DESC, id ASC
                    LIMIT $1
                    """,
                    config.settings.self_model_cluster_fallback_top_n,
                    list(SELF_NODE_TYPES),
                )
                cluster_source_ids = [r['id'] for r in fallback_rows]
                cluster_source = 'top_grounded_fallback'
            if cluster_source_ids:
                clusters = await cluster_concept_nodes(pool, cluster_source_ids)
                stats['concept_clusters'] = await _concept_cluster_accuracy(pool, clusters)
                stats['concept_cluster_source'] = cluster_source
        except Exception as e:
            log.debug("concept-cluster aggregation skipped: %s", e)
            stats['concept_clusters'] = []
            stats['concept_cluster_source'] = 'error'

    # Bridge stats (if provided)
    if bridge_stats:
        stats['bridge'] = {
            'extractions_triggered': getattr(bridge_stats, 'extractions_triggered', 0),
            'extractions_completed': getattr(bridge_stats, 'extractions_completed', 0),
            'errors': getattr(bridge_stats, 'errors', 0),
            'search_augmentations': getattr(bridge_stats, 'search_augmentations', 0),
        }

    return stats


# ── Freeform observations ─────────────────────────────────────


async def record_observations(
    pool: asyncpg.Pool,
    stats: dict,
    embedder: Any,
    previous_snapshot: dict | None = None,
) -> list[SelfObservation]:
    """Record freeform self-observations based on anomalous metrics.

    Scans current stats for anything noteworthy — unusual values,
    degraded performance, coverage gaps, etc. Each observation becomes
    a self_observation node in the graph.
    """
    observations: list[SelfObservation] = []

    # Coverage gaps — domains with few nodes but some presence
    for domain, count in stats.get('node_types', {}).items():
        if domain.startswith('self_'):
            continue  # don't self-observe self-observations
        if 0 < count < 10:  # exclude 0-node domains (no signal) and self_ types
            observations.append(SelfObservation(
                # Count in `data`, not the label: baking it in changed the
                # normalized_label every time the count moved, so the upsert
                # below never matched and each snapshot minted a new node.
                label=f"I have very few nodes about {domain}",
                kind='node_count', subject=domain, scope=SCOPE_TYPE,
                trigger='coverage_gap',
                data={'domain': domain, 'count': count},
            ))

    # Prediction failures by domain
    for domain, acc_data in stats.get('domain_accuracy', {}).items():
        if domain.startswith('self_'):
            continue
        accuracy = acc_data['accuracy']
        if accuracy < config.settings.self_model_limitation_threshold:
            observations.append(SelfObservation(
                label=f"My predictions about {domain} are often wrong",
                # Same kind as "are reliable": one question, two answers. A
                # domain flipping between them must UPDATE, not mint a rival row.
                kind='prediction_accuracy', subject=domain, scope=SCOPE_TYPE,
                trigger='prediction_failure',
                data={'domain': domain, 'accuracy': accuracy, **acc_data},
            ))
        elif accuracy >= config.settings.self_model_capability_threshold:
            # Asymmetric mortality (b): assert the STRONG "reliable" only on SUSTAINED evidence; a thin
            # sample (lucky streak) gets the hedged "mostly sound (N%)". Same gate + same structural
            # identity as the Phase-E backstop, so the two never duel (one would otherwise overwrite the
            # other's wording each cycle). Off → always "reliable" (byte-identical).
            _resolved = int(acc_data.get('confirmed') or 0) + int(acc_data.get('refuted') or 0)
            _sustained = (not config.settings.self_model_asymmetric_mortality) \
                or _resolved >= int(config.settings.self_model_positive_sustained_evidence)
            observations.append(SelfObservation(
                label=(f"My predictions about {domain} are reliable" if _sustained
                       else f"My predictions about {domain} are mostly sound ({round(accuracy * 100)}%)"),
                kind='prediction_accuracy', subject=domain, scope=SCOPE_TYPE,
                trigger='prediction_success',
                data={'domain': domain, 'accuracy': accuracy, **acc_data},
            ))

    # High error rate in bridge
    bridge = stats.get('bridge', {})
    if bridge.get('errors', 0) > 5:
        observations.append(SelfObservation(
            # Counter in `data`, not the label — see record_observations. A
            # moving count in the label mints a node per distinct value.
            label="My integration bridge is reporting errors",
            kind='bridge_errors',          # singleton: about the agent as a whole
            trigger='bridge_errors',
            data=bridge,
        ))

    # Hypothesis hit rate change (if previous snapshot exists).
    #
    # Skipped when either snapshot could not compute the stats: a metrics
    # outage is not a capability regression, and turning one into a persisted
    # self_observation would let an infrastructure failure rewrite the agent's
    # belief about itself. Absent hit_rate reads as 0 via .get(), which would
    # otherwise trip this comparison every time.
    _prev_h = (previous_snapshot or {}).get('hypotheses', {})
    _curr_h = stats.get('hypotheses', {})
    _stats_ok = not (_prev_h.get('stats_unavailable')
                     or _curr_h.get('stats_unavailable')
                     or 'hit_rate' not in _prev_h or 'hit_rate' not in _curr_h)
    if previous_snapshot and _stats_ok:
        prev_hit = _prev_h.get('hit_rate', 0)
        curr_hit = _curr_h.get('hit_rate', 0)
        if prev_hit > 0 and curr_hit < prev_hit * 0.7:
            observations.append(SelfObservation(
                label="My hypothesis hit rate is dropping",
                kind='hypothesis_hit_rate',    # singleton
                trigger='hypothesis_degradation',
                data={'previous': prev_hit, 'current': curr_hit},
            ))

    await persist_observations(pool, observations, embedder)
    return observations


async def persist_observations(pool, observations, embedder) -> int:
    """Write observations as `self_observation` nodes. Returns how many landed.

    Split out from `record_observations` because this is the IDENTITY BOUNDARY:
    it is the only place a SelfObservation becomes a row, and therefore the only
    place the "must declare a kind" contract can be enforced or tested. Six other
    producers in this module build SelfObservation objects that are never written
    — they drive pressure and counts — so the contract cannot live on the
    dataclass.
    """
    written = 0
    for obs in observations:
        embedding = embedder.embed(obs.label)
        source_ref = json.dumps([{"tier": "self_model", "trigger": obs.trigger}])
        # The observation's varying evidence (counts, accuracies, before/after
        # rates) rides in metadata and is REFRESHED on conflict. It used to be
        # inlined into the label, which changed the upsert key and so minted a new
        # node per snapshot instead of deepening one — the ON CONFLICT clause
        # below was already correct and simply never matched.
        # A prose summary alongside the raw values: the seed/prompt reader renders
        # `because`, and a bare jsonb blob ("{\"total\": 15, \"domain\": ...}")
        # in key order is not what belongs in an LLM prompt. detect_trends writes
        # its magnitude the same way.
        # A persisted observation MUST declare its identity. Six producers in
        # this module build SelfObservation objects that are never written
        # (attention, agent profiles, somatic, concern, reliability,
        # counterfactual) — they drive pressure and counts — so the contract is
        # enforced here, at the only place observations become rows, rather than
        # on the dataclass. Without this a new producer that starts persisting
        # would silently key on '' and collide with every other kindless row.
        if not obs.kind:
            log.warning(
                "self-model: refusing to persist an observation with no kind: %r",
                obs.label)
            continue

        _ev = obs.data or {}
        _pairs = ", ".join(f"{k} {v}" for k, v in _ev.items()
                           if isinstance(v, (int, float, str)))
        obs_meta = json.dumps({
            "trigger": obs.trigger,
            "evidence": _ev,
            **({"because": _pairs} if _pairs else {}),
        })

        await pool.execute("""
            INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding,
                                      groundedness, source_ids, salience, metadata)
            VALUES ($1, 'self_observation', $2, $3::vector, 1, $4::jsonb, 0.7, $5::jsonb)
            ON CONFLICT (normalized_label, node_type) WHERE NOT archived DO UPDATE SET
                -- The label is a RENDERING of current evidence, not the
                -- identity, so it is refreshed here. Before the identity was
                -- structural this line could not exist: changing the label WAS
                -- changing the key, which is what minted a row per snapshot.
                --
                -- The EMBEDDING goes with it. Each writer already computes a
                -- fresh vector and used to discard it on conflict, so
                -- "often wrong" -> "reliable" updated the prose while keeping the
                -- opposite answer's vector forever — and that vector drives
                -- recall and activation-based hypothesis seeding.
                label = $1,
                embedding = $3::vector,
                groundedness = symbol_nodes.groundedness + 1,
                salience = LEAST(1.0, symbol_nodes.salience + 0.1),
                metadata = COALESCE(symbol_nodes.metadata, '{}'::jsonb) || $5::jsonb,
                -- Refreshed too: a failure->success flip left the OLD trigger
                -- here, and promote_observations reads source_ids, so it kept
                -- classifying a now-reliable domain as a failure.
                source_ids = $4::jsonb,
                updated_at = NOW()
        """,
            obs.label,
            obs.identity(),
            json.dumps(embedding),
            source_ref,
            obs_meta,
        )
        written += 1

        # Create self_observes edges to related world-knowledge nodes if any
        if obs.data.get('domain'):
            # Find the most central node of this domain type
            central = await pool.fetchrow("""
                SELECT id FROM symbol_nodes
                WHERE node_type = $1 AND NOT archived
                ORDER BY groundedness DESC
                LIMIT 1
            """, obs.data['domain'])
            if central:
                obs.related_node_ids.append(central['id'])

    return written


# ── Structural-identity back-fill ───────────────────────────────────────

# Arbitrary but fixed: the advisory-lock key for the back-fill pass.
_BACKFILL_LOCK_ID = 0x5E1F1D01

# The canonical world node types (schema.sql line 18). Used to infer a legacy
# row's scope. Anchored to this CONSTANT rather than to whatever types happen to
# be live, because a graph with no live `concept` nodes would otherwise mis-scope
# every type-scoped assessment about `concept` as cluster-scoped — which a test
# caught. The live set is unioned in, so a deployment that adds a type still
# works.
_CANONICAL_WORLD_TYPES = frozenset({
    'entity', 'concept', 'event', 'property', 'agent', 'temporal',
})

# `trigger` is the observation writer's OWN discriminator, so mapping it to a
# kind is a rename, not an inference from prose. Anything not listed is left
# alone — see the docstring on why that is the safe direction.
_TRIGGER_TO_KIND = {
    'coverage_gap':           'node_count',
    'prediction_failure':     'prediction_accuracy',
    'prediction_success':     'prediction_accuracy',
    'bridge_errors':          'bridge_errors',
    'hypothesis_degradation': 'hypothesis_hit_rate',
}

_NODE_TYPE_TO_KIND = {
    'self_capability': 'prediction_skill',
    'self_limitation': 'prediction_skill',
    'self_coverage':   'coverage',
    'self_trend':      'accuracy_trend',
}

# Kinds that are about the agent as a whole and therefore need no subject.
_SINGLETON_KINDS = frozenset({'bridge_errors', 'hypothesis_hit_rate'})


def _backfill_identity_for(row, world_types: frozenset[str]) -> str | None:
    """The structural key for an existing row, or None if it cannot be known.

    Subject comes from STRUCTURED provenance only — `source_ids[].domain` for
    assessments and trends (recorded both before and after the stable-label fix),
    `metadata.evidence.domain` for observations the current writer produced. It is
    never parsed out of the label: three review rounds established that a label
    cannot distinguish a legacy row from a current one whose domain merely looks
    like a metric.
    """
    if is_self_identity(row['normalized_label']):
        return row['normalized_label']          # already re-keyed

    node_type = row['node_type']
    meta = row['metadata'] or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except (ValueError, TypeError):
            meta = {}

    source_ids = row['source_ids'] or []
    if isinstance(source_ids, str):
        try:
            source_ids = json.loads(source_ids)
        except (ValueError, TypeError):
            source_ids = []
    if not isinstance(source_ids, list):
        source_ids = []

    if node_type == 'self_observation':
        # `trigger` moved between the two writers: the PRE-FIX one put it in
        # `source_ids` ([{"tier": "self_model", "trigger": ...}]) and the current
        # one puts it in `metadata`. Reading only metadata made every pre-fix
        # observation unidentifiable by KIND, which hid the fact that its SUBJECT
        # is the thing actually unrecoverable — and made a mutation that guessed
        # the subject from prose undetectable, because no row ever reached that
        # code. Found by mutation testing, not by review.
        trigger = meta.get('trigger')
        if not trigger:
            for entry in source_ids:
                if isinstance(entry, dict) and entry.get('trigger'):
                    trigger = entry['trigger']
                    break
        kind = _TRIGGER_TO_KIND.get(trigger or '')
    else:
        kind = _NODE_TYPE_TO_KIND.get(node_type)
    if not kind:
        return None

    if kind in _SINGLETON_KINDS:
        return self_identity(kind)

    subject = None
    for entry in source_ids:
        if isinstance(entry, dict) and entry.get('domain'):
            subject = entry['domain']
            break
    if not subject:
        ev = meta.get('evidence')
        if isinstance(ev, dict):
            subject = ev.get('domain')
    if not subject:
        return None                              # unidentifiable — leave it

    # Scope: recorded by the current writer, inferred for older rows.
    #
    # The node_type path's subject is always a world node_type (it iterates
    # `stats['node_types']`); the cluster path's is a free-text cluster label. So
    # membership in the live node-type vocabulary decides it.
    #
    # THE ONE RESIDUAL AMBIGUITY, stated rather than hidden: a cluster whose label
    # is exactly a node_type name ("concept") is inferred as type-scoped and would
    # merge with the type-scoped assessment for the same kind. The data cannot
    # settle it — the distinguishing evidence was never persisted — and it is
    # self-healing, because every row written from now on records its scope.
    scope = None
    for entry in source_ids:
        if isinstance(entry, dict) and entry.get('scope'):
            scope = entry['scope']
            break
    if not scope:
        scope = SCOPE_TYPE if str(subject) in world_types else SCOPE_CLUSTER
    return self_identity(kind, str(subject), scope)


async def backfill_structural_identity(pool, *, dry_run: bool = False) -> dict:
    """Re-key existing self nodes onto their structural identity.

    Runs at startup, after migrations, before any self-model cycle — so the new
    writer never meets a graph it cannot match, which would mint a duplicate of
    every assessment. Idempotent: a row already carrying a `self:` key is treated
    as already done, and rows that cannot be identified are skipped every time,
    so repeated runs converge and then do nothing.

    MERGING IS THE POINT, not a side effect. Rows that were only ever one
    assessment collapse onto one key. That is sound precisely because the key is
    structural: two rows sharing (kind, subject) are the same assessment by
    construction — the claim that could not be made from prose. `groundedness` is
    SUMMED, because each orphan represents a re-observation that should have
    incremented the survivor and instead minted a row; the survivor is the
    most-grounded, tie-broken by lowest id so the run is deterministic.

    Losers are ARCHIVED, never deleted — they are the agent's observation history,
    and the unique index is partial (`WHERE NOT archived`) so an archived row does
    not hold its key.

    WHAT IS DELIBERATELY LEFT BEHIND: a pre-fix `self_observation` persisted only
    `{"tier": "self_model", "trigger": ...}` with no domain, so its subject is
    unrecoverable. Those rows keep their prose key, and that is what finally makes
    the cleanup sound — such a row is identifiable by LACKING a structural key,
    which no amount of parsing could establish. They are retired by
    docs/runbooks/retire-legacy-self-labels.md once a structural replacement has
    appeared.
    """
    stats = {'examined': 0, 'rekeyed': 0, 'merged': 0, 'unidentifiable': 0,
             'dry_run': dry_run}

    # A session-level advisory lock around the WHOLE pass, taken before the read.
    # Two processes starting together would otherwise each read the same groups
    # and each fold in the same losers. The lock is released on disconnect, so a
    # crashed holder does not wedge the next start.
    lock_conn = None
    if not dry_run:
        try:
            lock_conn = await pool.acquire()
            if not await lock_conn.fetchval(
                    "SELECT pg_try_advisory_lock($1)", _BACKFILL_LOCK_ID):
                log.info("self-model: identity back-fill already running elsewhere")
                await pool.release(lock_conn)
                stats['skipped_locked'] = True
                return stats
        except Exception as e:  # noqa: BLE001 — a pool without acquire() in tests
            log.debug("self-model: back-fill lock unavailable (%s)", e)
            if lock_conn is not None:
                try:
                    await pool.release(lock_conn)
                except Exception:  # noqa: BLE001,S110
                    pass
            lock_conn = None
    try:
        rows = await pool.fetch("""
            SELECT id, node_type, label, normalized_label, groundedness,
                   source_ids, metadata, created_at, updated_at
            FROM symbol_nodes
            WHERE node_type = ANY($1::text[]) AND NOT archived
            ORDER BY id
        """, list(SELF_NODE_TYPES))
    except Exception as e:  # noqa: BLE001 — startup must not fail on hygiene
        log.warning("self-model: identity back-fill could not read nodes: %s", e)
        stats['unavailable'] = True
        return stats

    # The live world node-type vocabulary, for scope inference.
    try:
        world_types = _CANONICAL_WORLD_TYPES | frozenset(
            r['node_type'] for r in await pool.fetch(
                "SELECT DISTINCT node_type FROM symbol_nodes WHERE NOT archived "
                "AND node_type <> ALL($1::text[])", list(SELF_NODE_TYPES)))
    except Exception:  # noqa: BLE001 — the canonical set alone still works
        world_types = _CANONICAL_WORLD_TYPES

    groups: dict[tuple[str, str], list] = {}
    for row in rows:
        stats['examined'] += 1
        key = _backfill_identity_for(row, world_types)
        if key is None:
            stats['unidentifiable'] += 1
            continue
        groups.setdefault((row['node_type'], key), []).append(row)

    for (node_type, key), members in groups.items():
        # The row that SURVIVES is the most grounded (stable id, most history),
        # but the ANSWER it carries must be the most RECENT. A review found the
        # reverse: an old "improving" row at groundedness 20 beat a new
        # "degrading" row at 2, and the survivor kept the stale label, metadata and
        # embedding while gaining a fresh `updated_at` — resurrecting an obsolete
        # belief and making it look current. Groundedness counts how often a
        # question was asked; it is not evidence that an answer is still true.
        members.sort(key=lambda r: (-int(r['groundedness'] or 0), int(r['id'])))
        winner, losers = members[0], members[1:]
        newest = max(members, key=lambda r: (r['updated_at'] or r['created_at'],
                                             int(r['id'])))
        already = is_self_identity(winner['normalized_label'])
        if already and not losers:
            continue                              # nothing to do

        extra = sum(int(r['groundedness'] or 0) for r in losers)
        if dry_run:
            stats['merged'] += len(losers)
            if not already:
                stats['rekeyed'] += 1
            continue

        # ONE TRANSACTION. Archiving losers and re-keying the winner were two
        # unprotected statements, and a review reproduced both failure modes: a
        # crash between them permanently excluded the losers from later runs so
        # their groundedness never reached the survivor (5+3 -> 5), and two
        # startups each folded in the same losers (5+3 -> 11).
        async with pool.acquire() as conn:
            async with conn.transaction():
                if losers:
                    await conn.execute(
                        "UPDATE symbol_nodes SET archived = TRUE, "
                        "updated_at = NOW() WHERE id = ANY($1::bigint[])",
                        [int(r['id']) for r in losers])
                await conn.execute(
                    "UPDATE symbol_nodes SET normalized_label = $2, "
                    "groundedness = groundedness + $3, label = $4, "
                    "metadata = $5, updated_at = NOW() WHERE id = $1",
                    int(winner['id']), key, extra,
                    newest['label'], newest['metadata'])
        stats['merged'] += len(losers)
        if not already:
            stats['rekeyed'] += 1

    if lock_conn is not None:
        try:
            await lock_conn.fetchval("SELECT pg_advisory_unlock($1)", _BACKFILL_LOCK_ID)
        finally:
            await pool.release(lock_conn)

    if stats['rekeyed'] or stats['merged']:
        log.info(
            "self-model identity back-fill%s: %d re-keyed, %d merged, "
            "%d left unidentifiable (of %d)",
            " (DRY RUN)" if dry_run else "", stats['rekeyed'], stats['merged'],
            stats['unidentifiable'], stats['examined'])
    return stats


# ── Observation promotion ─────────────────────────────────────


async def promote_observations(pool: asyncpg.Pool) -> list[dict]:
    """Promote clustered observations to typed self-nodes.

    Scans recent self_observation nodes. When 3+ observations share
    a trigger type + domain, they're promoted to a typed self-node
    (self_capability, self_limitation, etc.).
    """
    promoted = []

    # Find observation clusters by trigger + domain
    obs_rows = await pool.fetch("""
        SELECT id, label, source_ids, salience
        FROM symbol_nodes
        WHERE node_type = 'self_observation'
          AND NOT archived
          AND salience > 0.3
        ORDER BY created_at DESC
        LIMIT 200
    """)

    # Group by trigger type extracted from source_ids
    trigger_groups: dict[str, list[dict]] = defaultdict(list)
    for row in obs_rows:
        source_ids = row['source_ids'] if isinstance(row['source_ids'], list) else json.loads(row['source_ids'] or '[]')
        trigger = source_ids[0].get('trigger', 'unknown') if source_ids else 'unknown'
        trigger_groups[trigger].append(dict(row))

    promotion_count = config.settings.self_model_observation_promotion_count

    # Promote prediction failures → self_limitation
    failure_obs = trigger_groups.get('prediction_failure', [])
    # NB `failure_obs` is one row per FAILING DOMAIN, not one per repeat of the
    # same failure — and now that observation labels are stable, a chronically
    # failing single domain deepens ONE row rather than accumulating several. So
    # this threshold reads "at least N distinct domains are failing". That is a
    # defensible signal but it is NOT "I have seen this failure N times", which
    # the name suggests; use `groundedness` on the observation for that.
    if len(failure_obs) >= promotion_count:
        for obs in failure_obs[:5]:
            promoted.append({
                'source_observation_id': obs['id'],
                'label': obs['label'].replace("My predictions about", "I struggle with"),
                'node_type': 'self_limitation',
                'trigger': 'prediction_failure',
            })

    # Promote prediction successes → self_capability
    success_obs = trigger_groups.get('prediction_success', [])
    if len(success_obs) >= promotion_count:
        for obs in success_obs[:5]:
            promoted.append({
                'source_observation_id': obs['id'],
                'label': obs['label'].replace("My predictions about", "I'm good at"),
                'node_type': 'self_capability',
                'trigger': 'prediction_success',
            })

    # Promote coverage gaps → self_coverage
    gap_obs = trigger_groups.get('coverage_gap', [])
    if len(gap_obs) >= promotion_count:
        for obs in gap_obs[:5]:
            promoted.append({
                'source_observation_id': obs['id'],
                'label': obs['label'],
                'node_type': 'self_coverage',
                'trigger': 'coverage_gap',
            })

    return promoted


# ── Capability/limitation derivation ──────────────────────────


# ── Valence-aware capability framing ────────────────────────────────────
#
# A cluster capability label interpolates the predicted-outcome concept ("I'm good at predicting {X}
# outcomes"). When that outcome is NEGATIVE (a failure/inability), accurately foreseeing it is a real
# foresight skill — but the positive "I'm good at predicting {failure to locate config}" frame renders it
# as a capability ABOUT failure, a failure-identity that feeds a negative self-schema. We reframe the
# DISPLAY label to calibration/foresight over the underlying task ("I'm well-calibrated about locating
# config"); the identity KEY is `domain` (unchanged), so an existing row self-heals to the new label on
# its next cycle. Validated against live labels. (The node_type path interpolates a world node_type —
# entity/concept/event — which is never negative, so only the cluster path needs this.)
_NEG_OUTCOME_RE = re.compile(
    r'\b(?:fail(?:ure|ed|s|ing)?|unsuccessful|unable|inabilit\w*|cannot|struggl\w*|difficult\w*|error'
    r'|noop|block(?:ed|age)?|stall(?:ed)?|stuck|miss(?:ed|ing)?|lost|broken|deficit|unresolved|incomplete)\b',
    re.IGNORECASE)
# Leading failure frame we strip to recover the task; group 1 == 'to' marks a verb phrase to nominalise.
_FAIL_FRAME_RE = re.compile(
    r'^(?:the\s+)?(?:repeated|persistent|continued|stalled)?\s*'
    r'(?:failure|failed|inability|unable|unsuccessful|struggle|difficulty|trouble)\s+'
    r'(to|of|with|in|at)?\s*', re.IGNORECASE)
_TRAIL_FAIL_RE = re.compile(r'\s+(?:failure|failures|struggles?)$', re.IGNORECASE)
_VERB_ING = {'locate': 'locating', 'identify': 'identifying', 'find': 'finding', 'search': 'searching',
             'access': 'accessing', 'retrieve': 'retrieving', 'perform': 'performing', 'form': 'forming',
             'recognize': 'recognizing', 'parse': 'parsing', 'read': 'reading', 'resolve': 'resolving',
             'determine': 'determining', 'predict': 'predicting'}


def _capability_label(label_text: str) -> str | None:
    """Display label for a cluster `self_capability`. Positive/neutral outcome → the default
    "I'm good at predicting {X} outcomes". Negative-valence outcome → a valence-decoupled foresight
    label "I'm well-calibrated about {task}". None → skip minting (negative outcome with no clean task
    domain — don't assert a vacuous capability)."""
    if not _NEG_OUTCOME_RE.search(label_text):
        return f"I'm good at predicting {label_text} outcomes"
    m = _FAIL_FRAME_RE.match(label_text)
    domain, to_frame = label_text, False
    if m:
        to_frame = (m.group(1) or '').lower() == 'to'
        domain = label_text[m.end():].strip()
    domain = _TRAIL_FAIL_RE.sub('', domain).strip().strip("'\" ")
    if to_frame and domain:
        first, _, rest = domain.partition(' ')
        ing = _VERB_ING.get(first.lower())
        if ing:
            domain = f"{ing} {rest}".strip()
    if len(domain) < 3 or _NEG_OUTCOME_RE.search(domain):
        return None  # un-strippable pure-negative → skip minting
    return f"I'm well-calibrated about {domain}"


async def derive_assessments(
    pool: asyncpg.Pool,
    stats: dict,
    embedder: Any,
) -> tuple[list[SelfAssessment], list[SelfAssessment]]:
    """Derive capability and limitation assessments from aggregate stats.

    No LLM call — pure SQL aggregation + template labels.
    """
    capabilities: list[SelfAssessment] = []
    limitations: list[SelfAssessment] = []

    # Per-domain prediction accuracy (existing node_type path)
    for domain, acc_data in stats.get('domain_accuracy', {}).items():
        if domain.startswith('self_'):
            continue

        accuracy = acc_data['accuracy']
        total = acc_data['total']

        if accuracy >= config.settings.self_model_capability_threshold:
            cap = SelfAssessment(
                label=f"I'm good at predicting {domain} outcomes",
                node_type='self_capability',
                kind='prediction_skill', scope=SCOPE_TYPE,
                domain=domain,
                confidence=accuracy,
                evidence=acc_data,
            )
            capabilities.append(cap)

        elif accuracy <= config.settings.self_model_limitation_threshold:
            lim = SelfAssessment(
                label=f"I struggle with {domain} predictions",
                node_type='self_limitation',
                kind='prediction_skill', scope=SCOPE_TYPE,
                domain=domain,
                confidence=1.0 - accuracy,  # high confidence in limitation
                evidence=acc_data,
            )
            limitations.append(lim)

    # 0.5.2: per-concept-cluster prediction accuracy. Same threshold
    # logic as the node_type path, but the labels are domain-meaningful
    # ("I'm good at predicting black hole outcomes") rather than
    # node_type-level ("I'm good at predicting concept outcomes").
    # Both paths run — they're additive.
    for cluster in stats.get('concept_clusters', []):
        total = cluster.get('total', 0)
        if total < config.settings.self_model_min_evidence:
            continue

        accuracy = cluster.get('accuracy', 0)
        label_text = cluster.get('label', '')
        if not label_text or label_text.startswith('self_'):
            continue

        # `evidence` captures both the prediction stats and the cluster
        # membership so a reviewer can audit which nodes fed the assessment.
        # `central_node_id` is the link the downstream upsert uses to
        # connect this self-assessment back to the actual concept node —
        # without it, the existing `WHERE node_type = $1` lookup at the
        # upsert site would miss because cluster labels are node labels,
        # not node_types (codex 0.5.2 P2).
        evidence = {
            **{k: v for k, v in cluster.items() if k != 'node_ids'},
            'aggregation': 'concept_cluster',
            'sample_node_ids': cluster.get('node_ids', [])[:8],
        }

        if accuracy >= config.settings.self_model_capability_threshold:
            # Valence-aware label: accurately predicting a NEGATIVE outcome is foresight, not a
            # capability ABOUT failure — see _capability_label. `domain` (the identity key) is
            # unchanged, so an existing failure-flavoured row self-heals to the reframed label.
            cap_label = _capability_label(label_text)
            if cap_label is not None:  # None → negative outcome with no clean task domain; skip minting
                capabilities.append(SelfAssessment(
                    label=cap_label,
                    node_type='self_capability',
                    kind='prediction_skill', scope=SCOPE_CLUSTER,
                    domain=label_text,
                    confidence=accuracy,
                    evidence=evidence,
                ))
        elif accuracy <= config.settings.self_model_limitation_threshold:
            limitations.append(SelfAssessment(
                label=f"I struggle with {label_text} predictions",
                node_type='self_limitation',
                kind='prediction_skill', scope=SCOPE_CLUSTER,
                domain=label_text,
                confidence=1.0 - accuracy,
                evidence=evidence,
            ))

    # 0.5.5: per-concept-cluster coverage density. The prediction-accuracy
    # loop above only fires when clusters have resolved-prediction data.
    # Deployments that haven't started grounding predictions yet still
    # get useful concept-level assessments here based on cluster size and
    # average groundedness — same shape as the node_type coverage path
    # below, but with domain-meaningful labels ("dense knowledge about
    # black hole thermodynamics" instead of "dense knowledge about
    # concept").
    for cluster in stats.get('concept_clusters', []):
        size = cluster.get('size', 0)
        if size < 5:
            continue
        label_text = cluster.get('label', '')
        if not label_text or label_text.startswith('self_'):
            continue
        avg_grounded = cluster.get('avg_groundedness', 0) or 0
        central_node_id = cluster.get('central_node_id')
        coverage_evidence = {
            'aggregation': 'concept_cluster',
            'size': size,
            'avg_groundedness': avg_grounded,
            'central_node_id': central_node_id,
            'sample_node_ids': cluster.get('node_ids', [])[:8],
        }
        if size >= 20:
            capabilities.append(SelfAssessment(
                label=f"I have dense knowledge about {label_text}",
                node_type='self_coverage',
                # Same kind as "sparse coverage": one question, two answers.
                kind='coverage', scope=SCOPE_CLUSTER,
                domain=label_text,
                confidence=min(1.0, size / 200),
                evidence=coverage_evidence,
            ))
        elif size < 10:
            limitations.append(SelfAssessment(
                label=f"I have sparse coverage of {label_text}",
                node_type='self_coverage',
                kind='coverage', scope=SCOPE_CLUSTER,
                domain=label_text,
                confidence=0.5,
                evidence=coverage_evidence,
            ))

    # Coverage density (legacy node-type path)
    for domain, count in stats.get('node_types', {}).items():
        if domain.startswith('self_'):
            continue

        if count >= 50:
            capabilities.append(SelfAssessment(
                label=f"I have dense knowledge about {domain}",
                node_type='self_coverage',
                kind='coverage', scope=SCOPE_TYPE,
                domain=domain,
                confidence=min(1.0, count / 200),
                evidence={'node_count': count},
            ))
        elif count < 10 and count > 0:
            limitations.append(SelfAssessment(
                label=f"I have sparse coverage of {domain}",
                node_type='self_coverage',
                kind='coverage', scope=SCOPE_TYPE,
                domain=domain,
                confidence=0.5,
                evidence={'node_count': count},
            ))

    # Upsert assessment nodes
    written_ids: list[int] = []
    for assessment in capabilities + limitations:
        embedding = embedder.embed(assessment.label)
        source_ref = json.dumps([{
            "tier": "self_model",
            "domain": assessment.domain,
            # Persisted so a future back-fill never has to INFER the scope. The
            # first one did, because `assessment.evidence` — which carried
            # `aggregation: concept_cluster` — was only ever read in memory and
            # thrown away, leaving no record of which path produced a row.
            "scope": assessment.scope,
            "confidence": assessment.confidence,
        }])

        row = await pool.fetchrow("""
            INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding,
                                      groundedness, source_ids, salience)
            VALUES ($1, $2, $3, $4::vector, 1, $5::jsonb, $6)
            ON CONFLICT (normalized_label, node_type) WHERE NOT archived DO UPDATE SET
                -- The label is a RENDERING of current evidence, not the
                -- identity, so it is refreshed here. Before the identity was
                -- structural this line could not exist: changing the label WAS
                -- changing the key, which is what minted a row per snapshot.
                --
                -- The EMBEDDING goes with it. Each writer already computes a
                -- fresh vector and used to discard it on conflict, so
                -- "often wrong" -> "reliable" updated the prose while keeping the
                -- opposite answer's vector forever — and that vector drives
                -- recall and activation-based hypothesis seeding.
                label = $1,
                embedding = $4::vector,
                groundedness = symbol_nodes.groundedness + 1,
                -- REPLACE, not append. While the enrichment bug orphaned this
                -- node every cycle, `||` was bounded by the row's short life;
                -- with a stable identity the row lives forever and this grew by
                -- an entry per cycle, on a hot path that re-reads and json.loads
                -- the whole array each time. The current provenance is what
                -- callers want, and `groundedness` already carries the count.
                -- detect_trends' upsert has always done it this way.
                source_ids = $5::jsonb,
                salience = GREATEST(symbol_nodes.salience, $6),
                updated_at = NOW()
            RETURNING id
        """,
            assessment.label,
            assessment.node_type,
            assessment.identity(),
            json.dumps(embedding),
            source_ref,
            assessment.confidence,
        )

        if row:
            written_ids.append(int(row['id']))
            # Create self_capable_of or self_limited_by edge to domain's
            # central node. 0.5.2 / codex P2: the concept-cluster path
            # sets `domain` to a node label like "black hole thermodynamics"
            # rather than a node_type, so the original `WHERE node_type = $1`
            # lookup misses entirely on cluster-derived assessments and the
            # edge would never be created. Check evidence['central_node_id']
            # first (populated by the concept-cluster path); fall back to
            # the legacy node_type lookup for node-type-aggregated
            # assessments.
            central = None
            central_id_hint = None
            try:
                central_id_hint = assessment.evidence.get('central_node_id')
            except AttributeError:
                pass
            if central_id_hint is not None:
                central = await pool.fetchrow(
                    "SELECT id FROM symbol_nodes WHERE id = $1 AND NOT archived",
                    central_id_hint,
                )
            if central is None:
                central = await pool.fetchrow("""
                    SELECT id FROM symbol_nodes
                    WHERE node_type = $1 AND NOT archived
                    ORDER BY groundedness DESC LIMIT 1
                """, assessment.domain)

            if central:
                edge_type = 'self_capable_of' if assessment.node_type == 'self_capability' else 'self_limited_by'
                if assessment.node_type == 'self_coverage':
                    edge_type = 'self_covers'

                # The self-assessment node is the edge's grounding SOURCE; a stable {tier,id} ref makes
                # groundedness/source_ids idempotent per source (mirrors graph.upsert_edge), so re-
                # assessment can't manufacture groundedness.
                self_src = json.dumps([{"tier": "self_model", "id": int(row['id'])}])
                await pool.execute("""
                    INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness, source_ids)
                    VALUES ($1, $2, $3, $4, $5, 1, $6::jsonb)
                    ON CONFLICT (source_id, target_id, edge_type) DO UPDATE SET
                        -- T116/T064: `weight` is PLASTICITY-owned — a self-model reassessment must NOT
                        -- restore an LTD-weakened self-edge (self_capable_of/self_limited_by/self_covers
                        -- are plasticity-reachable). Corroboration rides on `confidence`, not weight.
                        confidence = GREATEST(symbol_edges.confidence, $5),
                        -- T116: groundedness is now IDEMPOTENT (was a naked `+ 1` with source_ids='[]',
                        -- so EVERY reassessment cycle inflated it with no provenance — a monotonic drift).
                        -- The edge's only source IS its source node (also the conflict key), so once the
                        -- ref is recorded the guard is always true → groundedness pins at 1. That's
                        -- correct: "how often reassessed" is the NODE's groundedness (line ~1545), not the
                        -- edge's. source_ids is REPLACED with the current ref (never `||` appended — this
                        -- file's rows have a stable identity and live forever, so an append grows unbounded;
                        -- groundedness carries the count, the array carries current provenance — matching
                        -- the node upsert convention above). Legacy '[]' rows take one benign +1, then pin.
                        groundedness = symbol_edges.groundedness
                            + CASE WHEN symbol_edges.source_ids @> $6::jsonb THEN 0 ELSE 1 END,
                        source_ids = $6::jsonb,
                        updated_at = NOW()
                """,
                    row['id'],
                    central['id'],
                    edge_type,
                    assessment.confidence,
                    assessment.confidence,
                    self_src,
                )

    # ── Retire the opposite verdict ──
    #
    # `self_capability` and `self_limitation` are two ANSWERS to one question, and
    # they share a key (`self:prediction_skill:<subject>`) — they differ only by
    # node_type, which is the structural statement of exactly that. So the upsert
    # cannot reconcile them, and a domain that went good→bad left BOTH rows live:
    # verified on a throwaway database, the agent ended up asserting "I'm good at
    # predicting entity outcomes" AND "I struggle with entity predictions" at the
    # same time, with both surfaced into its own prompt and both seeding
    # hypotheses.
    #
    # This predates the identity refactor; the refactor is what made it visible
    # and made the fix sound, because "same question" is now something the data
    # says rather than something a string comparison guesses.
    #
    # Rows written by THIS cycle are excluded. The node_type path and the cluster
    # path can both emit for the same subject, and if they disagree they would
    # otherwise archive each other and leave nothing.
    if written_ids:
        try:
            await pool.execute("""
                UPDATE symbol_nodes o
                SET archived = TRUE, updated_at = NOW()
                WHERE o.node_type IN ('self_capability', 'self_limitation')
                  AND NOT o.archived
                  AND NOT (o.id = ANY($1::bigint[]))
                  AND EXISTS (
                      SELECT 1 FROM symbol_nodes cur
                      WHERE cur.id = ANY($1::bigint[])
                        AND cur.normalized_label = o.normalized_label
                        AND cur.node_type <> o.node_type
                  )
            """, written_ids)
        except Exception as e:  # noqa: BLE001 — never fail a cycle on reconciliation
            log.debug("self-model: opposite-verdict retirement skipped (%s)", e)

    return capabilities, limitations


# ── Trend detection ───────────────────────────────────────────


async def detect_trends(pool: asyncpg.Pool, embedder: Any) -> list[dict]:
    """Compare recent snapshots to detect improving/degrading trends.

    Creates self_trend nodes when a metric consistently changes direction
    over TREND_WINDOW consecutive snapshots.
    """
    window = config.settings.self_model_trend_window
    snapshots = await pool.fetch("""
        SELECT id, snapshot_data, created_at
        FROM self_model_snapshots
        ORDER BY created_at DESC
        LIMIT $1
    """, window)

    if len(snapshots) < 3:
        return []  # not enough data for trend detection

    trends = []
    snapshots = list(reversed(snapshots))  # chronological order

    # Track domain accuracy over time
    domain_accuracy_series: dict[str, list[float]] = defaultdict(list)
    for snap in snapshots:
        data = snap['snapshot_data'] if isinstance(snap['snapshot_data'], dict) else json.loads(snap['snapshot_data'])
        for domain, acc_data in data.get('domain_accuracy', {}).items():
            if domain.startswith('self_'):
                continue
            domain_accuracy_series[domain].append(acc_data.get('accuracy', 0))

    for domain, series in domain_accuracy_series.items():
        if len(series) < 3:
            continue

        # Check if consistently improving (each value > previous)
        improving = all(series[i] > series[i-1] for i in range(1, len(series)))
        degrading = all(series[i] < series[i-1] for i in range(1, len(series)))

        if improving:
            delta = series[-1] - series[0]
            label = f"My accuracy on {domain} is improving"
            node_type = 'self_trend'
            edge_type = 'self_improves_at'
            trends.append({'label': label, 'domain': domain, 'direction': 'improving', 'delta': delta})
        elif degrading:
            delta = series[0] - series[-1]
            label = f"My accuracy on {domain} is degrading"
            node_type = 'self_trend'
            edge_type = 'self_degrades_at'
            trends.append({'label': label, 'domain': domain, 'direction': 'degrading', 'delta': delta})
        else:
            continue

        # Create/update trend node
        embedding = embedder.embed(label)
        source_ref = json.dumps([{"tier": "self_model", "trend": trends[-1]['direction'], "domain": domain}])
        # Magnitude and window in metadata, refreshed each firing. The label used
        # to carry "(+23% over last 4 cycles)", which changed on every firing BY
        # CONSTRUCTION (the delta is what moved) and so minted a node per firing.
        # `self_trend` IS prompt-surfaced, so dropping it from the label without
        # persisting it here would have lost the magnitude entirely: _observe
        # discards the returned dict and snapshots do not record trends.
        trend_meta = json.dumps({
            "direction": trends[-1]['direction'],
            "delta": round(float(delta), 4),
            "window_cycles": len(series),
            "because": (f"{'+' if trends[-1]['direction'] == 'improving' else '-'}"
                        f"{abs(delta):.0%} over the last {len(series)} cycles"),
        })

        row = await pool.fetchrow("""
            INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding,
                                      groundedness, source_ids, salience, metadata)
            VALUES ($1, $2, $3, $4::vector, 1, $5::jsonb, 0.8, $6::jsonb)
            ON CONFLICT (normalized_label, node_type) WHERE NOT archived DO UPDATE SET
                -- The label is a RENDERING of current evidence, not the
                -- identity, so it is refreshed here. Before the identity was
                -- structural this line could not exist: changing the label WAS
                -- changing the key, which is what minted a row per snapshot.
                --
                -- The EMBEDDING goes with it. Each writer already computes a
                -- fresh vector and used to discard it on conflict, so
                -- "often wrong" -> "reliable" updated the prose while keeping the
                -- opposite answer's vector forever — and that vector drives
                -- recall and activation-based hypothesis seeding.
                label = $1,
                embedding = $4::vector,
                groundedness = symbol_nodes.groundedness + 1,
                salience = LEAST(1.0, symbol_nodes.salience + 0.1),
                source_ids = $5::jsonb,
                metadata = COALESCE(symbol_nodes.metadata, '{}'::jsonb) || $6::jsonb,
                updated_at = NOW()
            RETURNING id
        """, label, node_type, self_identity('accuracy_trend', domain, SCOPE_TYPE),
             json.dumps(embedding),
             source_ref, trend_meta)

        if row:
            central = await pool.fetchrow("""
                SELECT id FROM symbol_nodes
                WHERE node_type = $1 AND NOT archived
                ORDER BY groundedness DESC LIMIT 1
            """, domain)

            if central:
                # T116: same idempotent groundedness + current-provenance (REPLACE, not append) as the
                # assessment edge above — was a naked `+ 1` with source_ids='[]' (a monotonic per-cycle
                # drift, no provenance). The trend node is the edge's source; groundedness pins at 1.
                # weight is left untouched (plasticity-owned) — this upsert never reset it, and must not.
                self_src = json.dumps([{"tier": "self_model", "id": int(row['id'])}])
                await pool.execute("""
                    INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness, source_ids)
                    VALUES ($1, $2, $3, 0.5, 0.5, 1, $4::jsonb)
                    ON CONFLICT (source_id, target_id, edge_type) DO UPDATE SET
                        groundedness = symbol_edges.groundedness
                            + CASE WHEN symbol_edges.source_ids @> $4::jsonb THEN 0 ELSE 1 END,
                        source_ids = $4::jsonb,
                        updated_at = NOW()
                """, row['id'], central['id'], edge_type, self_src)

    return trends


# ── Self-plasticity ───────────────────────────────────────────


async def apply_self_plasticity(pool: asyncpg.Pool, stats: dict):
    """Apply LTP/LTD to self-model edges based on recent evidence.

    - Predictions confirmed in domain X → LTP on self_capable_of edges for X
    - Predictions refuted in domain X → LTD on self_capable_of edges for X
    """
    for domain, acc_data in stats.get('domain_accuracy', {}).items():
        if domain.startswith('self_'):
            continue

        # Find self_capable_of or self_limited_by edges for this domain
        self_edges = await pool.fetch("""
            SELECT e.id, e.edge_type, e.ltp_score, e.ltd_score
            FROM symbol_edges e
            JOIN symbol_nodes n ON n.id = e.source_id
            WHERE n.node_type IN ('self_capability', 'self_limitation', 'self_coverage')
              AND e.edge_type IN ('self_capable_of', 'self_limited_by', 'self_covers')
            AND EXISTS (
                SELECT 1 FROM symbol_nodes t
                WHERE t.id = e.target_id AND t.node_type = $1
            )
        """, domain)

        if not self_edges:
            continue

        accuracy = acc_data['accuracy']
        edge_ids = [e['id'] for e in self_edges]

        if accuracy >= config.settings.self_model_capability_threshold:
            # Good accuracy → strengthen capability edges
            from nmem_sym.plasticity import apply_ltp
            await apply_ltp(pool, edge_ids, strength=0.05)

        elif accuracy <= config.settings.self_model_limitation_threshold:
            # Poor accuracy → weaken capability edges, strengthen limitation edges
            cap_edges = [e['id'] for e in self_edges if e['edge_type'] == 'self_capable_of']
            lim_edges = [e['id'] for e in self_edges if e['edge_type'] == 'self_limited_by']

            if cap_edges:
                from nmem_sym.plasticity import apply_ltd
                # Poor accuracy weakens a capability edge — it recovers when accuracy improves, NOT via
                # confirming memory, so this is 'capability', never recovery-eligible 'contradiction'. (T120)
                await apply_ltd(pool, cap_edges, strength=0.05, cause="capability")
            if lim_edges:
                from nmem_sym.plasticity import apply_ltp
                await apply_ltp(pool, lim_edges, strength=0.05)


# ── Attention pattern analysis ─────────────────────────────


async def analyze_attention_patterns(pool: asyncpg.Pool) -> list[SelfObservation]:
    """Detect fixation, neglect, and skew in drive firing patterns.

    Scans drive_history for:
    - Fixation: same drive fires 5+ times consecutively
    - Neglect: drive pressure > 0.5 for 10+ entries without firing
    - Skew: one drive fires > 60% of total firings
    """
    observations: list[SelfObservation] = []

    # Get recent drive history (last 200 entries)
    history = await pool.fetch("""
        SELECT drive_name, pressure, fired, created_at
        FROM drive_history
        ORDER BY created_at DESC
        LIMIT 200
    """)

    if len(history) < 20:
        return observations  # not enough data

    history = list(reversed(history))  # chronological order

    # Detect fixation: consecutive firings of same drive
    fired_sequence = [h['drive_name'] for h in history if h['fired']]
    if fired_sequence:
        max_consecutive = 1
        current_run = 1
        fixated_drive = fired_sequence[0]
        for i in range(1, len(fired_sequence)):
            if fired_sequence[i] == fired_sequence[i - 1]:
                current_run += 1
                if current_run > max_consecutive:
                    max_consecutive = current_run
                    fixated_drive = fired_sequence[i]
            else:
                current_run = 1

        if max_consecutive >= 5:
            observations.append(SelfObservation(
                label=f"I'm fixated on the {fixated_drive} drive",
                trigger='attention_fixation',
                data={'drive': fixated_drive, 'consecutive': max_consecutive},
            ))

    # Detect neglect: high pressure but never fires
    drive_entries: dict[str, list[dict]] = defaultdict(list)
    for h in history:
        drive_entries[h['drive_name']].append(h)

    for drive_name, entries in drive_entries.items():
        high_pressure_count = sum(1 for e in entries if e['pressure'] > 0.5)
        fire_count = sum(1 for e in entries if e['fired'])

        if high_pressure_count >= 10 and fire_count == 0:
            observations.append(SelfObservation(
                label=f"I'm neglecting the {drive_name} drive",
                trigger='attention_neglect',
                data={'drive': drive_name, 'high_pressure_count': high_pressure_count},
            ))

    # Detect skew: one drive dominates firings
    if fired_sequence:
        fire_counts = Counter(fired_sequence)
        total_fires = len(fired_sequence)
        for drive, count in fire_counts.most_common(1):
            ratio = count / total_fires
            if ratio > 0.6 and total_fires >= 10:
                observations.append(SelfObservation(
                    # Ratio is already in `data` below. These observations are
                    # returned, not persisted by this function, so the immediate
                    # benefit is a stable label for whoever does persist them —
                    # not a dedup here.
                    label=f"My attention is skewed toward {drive}",
                    trigger='attention_skew',
                    data={'drive': drive, 'ratio': round(ratio, 3), 'count': count, 'total': total_fires},
                ))

    return observations


def analyze_concern_neglect(concerns, now: float) -> list[SelfObservation]:
    """Per-concern neglect — the object-level analogue of drive neglect.

    `analyze_attention_patterns` asks "am I neglecting a whole *drive*?".
    This asks the sharper question the drive system was built for: "is there a
    *specific problem* that keeps recurring but that I never actually act on?".
    A concern reinforced many times yet never targeted by a fired intent
    (times_acted == 0), and old enough to have had the chance, is neglected.

    Pure/in-memory: reads the live ConcernStore, no DB. Returns one observation
    per neglected concern (caller boosts them so they can win the arbiter).
    """
    observations: list[SelfObservation] = []
    if concerns is None:
        return observations

    for c in concerns.all():
        age = now - c.created_at
        if (
            c.times_reinforced >= config.settings.concern_neglect_min_reinforced
            and c.times_acted == 0
            and age >= config.settings.concern_neglect_min_age_s
        ):
            observations.append(SelfObservation(
                label=(
                    f"I keep ignoring the {c.drive} concern "
                    f"'{c.description}' — it recurred {c.times_reinforced} "
                    f"times but I have never acted on it"
                ),
                trigger='concern_neglect',
                data={
                    'drive': c.drive,
                    'key': c.key,
                    'target_kind': c.target_kind,
                    'target_ref': c.target_ref,
                    'times_reinforced': c.times_reinforced,
                },
            ))
    return observations


async def analyze_reliability(pool) -> list[SelfObservation]:
    """Reliability as a self-model dimension (0.9.0).

    Aggregate track record with external requestors — repeatedly breaching
    obligations is a self-observed limitation, the social analogue of a
    capability gap.
    """
    observations: list[SelfObservation] = []
    try:
        row = await pool.fetchrow("""
            SELECT COALESCE(SUM(obligations_fulfilled), 0) AS fulfilled,
                   COALESCE(SUM(obligations_missed), 0)    AS missed
            FROM symbol_requestors
        """)
    except Exception:
        return observations
    if not row:
        return observations
    fulfilled, missed = int(row["fulfilled"]), int(row["missed"])
    total = fulfilled + missed
    if total < config.settings.reliability_min_observations:
        return observations
    reliability = fulfilled / total
    if reliability < config.settings.reliability_concern_threshold:
        observations.append(SelfObservation(
            label=(f"I'm becoming unreliable — {fulfilled} obligations fulfilled "
                   f"but {missed} missed ({reliability:.0%})"),
            trigger='low_reliability',
            data={'fulfilled': fulfilled, 'missed': missed,
                  'reliability': round(reliability, 3)},
        ))
    return observations


# ── Agent perception profiling ────────────────────────────


async def analyze_agent_profiles(
    pool: asyncpg.Pool,
    embedder: Any,
) -> list[SelfObservation]:
    """Build per-agent capability profiles from symbol graph attribution.

    Aggregates source_ids[agent] from symbol_nodes to determine which agents
    contributed which knowledge domains, and how often their knowledge is
    accessed by other agents.
    """
    observations: list[SelfObservation] = []

    # Per-agent symbol contributions by domain
    try:
        agent_rows = await pool.fetch("""
            SELECT
                elem->>'agent' AS agent_id,
                n.node_type AS domain,
                COUNT(*) AS cnt
            FROM symbol_nodes n,
                 jsonb_array_elements(n.source_ids) AS elem
            WHERE NOT n.archived
              AND elem->>'agent' IS NOT NULL
              AND n.node_type NOT LIKE 'self_%'
            GROUP BY elem->>'agent', n.node_type
            ORDER BY cnt DESC
        """)
    except Exception:
        return observations  # source_ids may not contain agent keys

    if not agent_rows:
        return observations

    # Build profiles
    profiles: dict[str, dict] = {}
    for r in agent_rows:
        agent = r['agent_id']
        if agent not in profiles:
            profiles[agent] = {'symbol_count': 0, 'domains': {}}
        profiles[agent]['symbol_count'] += r['cnt']
        profiles[agent]['domains'][r['domain']] = r['cnt']

    # Generate observations per agent
    for agent_id, profile in profiles.items():
        # Strong domains (>= 20 symbols)
        strong = [d for d, c in profile['domains'].items() if c >= 20]
        # Weak domains (< 5 symbols)
        weak = [d for d, c in profile['domains'].items() if c < 5 and c > 0]

        if strong:
            observations.append(SelfObservation(
                label=f"Agent '{agent_id}' is strong in {', '.join(strong[:5])}",
                trigger='agent_strength',
                data={'agent_id': agent_id, 'strong_domains': strong, 'symbol_count': profile['symbol_count']},
            ))

        if weak and len(weak) > len(strong):
            observations.append(SelfObservation(
                label=f"Agent '{agent_id}' has sparse coverage in {', '.join(weak[:5])}",
                trigger='agent_weakness',
                data={'agent_id': agent_id, 'weak_domains': weak},
            ))

    # Overall: which agent contributes the most?
    if len(profiles) >= 2:
        sorted_agents = sorted(profiles.items(), key=lambda x: x[1]['symbol_count'], reverse=True)
        top = sorted_agents[0]
        bottom = sorted_agents[-1]
        if top[1]['symbol_count'] > bottom[1]['symbol_count'] * 5:
            observations.append(SelfObservation(
                label=f"Knowledge is heavily concentrated in agent '{top[0]}' vs '{bottom[0]}'",
                trigger='agent_imbalance',
                data={'top_agent': top[0], 'top_count': top[1]['symbol_count'],
                      'bottom_agent': bottom[0], 'bottom_count': bottom[1]['symbol_count']},
            ))

    return observations


# ── Somatic marker analysis ───────────────────────────────


async def analyze_somatic_markers(pool: asyncpg.Pool) -> list[SelfObservation]:
    """Observe edges with extreme somatic markers.

    Edges with strong negative markers indicate paths where past predictions
    repeatedly failed. Edges with strong positive markers indicate reliable paths.
    """
    observations: list[SelfObservation] = []

    # Find edges with strong negative markers (past failures)
    negative_rows = await pool.fetch("""
        SELECT e.id, e.edge_type, e.somatic_marker,
               sn.label AS source_label, sn.node_type AS source_type,
               tn.label AS target_label, tn.node_type AS target_type
        FROM symbol_edges e
        JOIN symbol_nodes sn ON sn.id = e.source_id
        JOIN symbol_nodes tn ON tn.id = e.target_id
        WHERE e.somatic_marker < -0.3
        ORDER BY e.somatic_marker ASC
        LIMIT 10
    """)

    for r in negative_rows:
        observations.append(SelfObservation(
            label=(
                f"Edge [{r['source_label']}]→{r['edge_type']}→[{r['target_label']}] "
                f"has a strong negative somatic marker ({r['somatic_marker']:.2f}) — "
                f"past predictions through it have often failed"
            ),
            trigger='somatic_negative',
            data={
                'edge_id': r['id'],
                'edge_type': r['edge_type'],
                'marker': float(r['somatic_marker']),
                'source_type': r['source_type'],
                'target_type': r['target_type'],
            },
        ))

    # Summary: count of negative vs positive markers by domain
    domain_markers = await pool.fetch("""
        SELECT sn.node_type AS domain,
               COUNT(*) FILTER (WHERE e.somatic_marker < -0.3) AS negative_count,
               COUNT(*) FILTER (WHERE e.somatic_marker > 0.3) AS positive_count,
               AVG(e.somatic_marker) AS avg_marker
        FROM symbol_edges e
        JOIN symbol_nodes sn ON sn.id = e.source_id
        WHERE ABS(e.somatic_marker) > 0.1
        GROUP BY sn.node_type
        HAVING COUNT(*) >= 3
    """)

    for r in domain_markers:
        if r['negative_count'] > r['positive_count'] * 2:
            observations.append(SelfObservation(
                label=(
                    f"Domain '{r['domain']}' has predominantly negative somatic markers "
                    f"({r['negative_count']} negative vs {r['positive_count']} positive, "
                    f"avg marker {r['avg_marker']:.2f}) — paths in this domain are unreliable"
                ),
                trigger='somatic_domain_negative',
                data={
                    'domain': r['domain'],
                    'negative_count': r['negative_count'],
                    'positive_count': r['positive_count'],
                    'avg_marker': float(r['avg_marker']),
                },
            ))

    return observations


# ── Counterfactual self-reflection ─────────────────────────


async def run_counterfactual_analysis(
    pool: asyncpg.Pool,
    graph: "SymbolGraph",
    max_predictions: int = 3,
) -> list[SelfObservation]:
    """Replay refuted predictions with altered parameters.

    For each recently refuted prediction, re-runs activation with:
    a) Stricter threshold (1.5x)
    b) Fewer hops (max_hops - 1)

    If the refuted outcome disappears under the altered parameters,
    the system observes: "I would have avoided this mistake with stricter thresholds."
    """
    observations: list[SelfObservation] = []

    # Find recently refuted predictions with causal paths
    refuted = await pool.fetch("""
        SELECT id, action_description, outcome_label, outcome_node_id,
               causal_path_nodes, causal_path_edges
        FROM symbol_predictions
        WHERE status = 'refuted'
          AND resolved_at > NOW() - INTERVAL '48 hours'
          AND jsonb_array_length(COALESCE(causal_path_edges, '[]'::jsonb)) >= 2
        ORDER BY resolved_at DESC
        LIMIT $1
    """, max_predictions)

    if not refuted:
        return observations

    from nmem_sym.activation import spread_activation, ActivationParams, QUERY_PARAMS

    for pred in refuted:
        outcome_id = pred['outcome_node_id']
        if outcome_id is None:
            continue

        action = pred['action_description'] or ''
        outcome_label = pred['outcome_label'] or ''

        # Skip degenerate predictions with empty action/outcome
        if not action.strip() or not outcome_label.strip():
            continue

        try:
            action_emb = graph.embedder.embed(action)
        except Exception:
            continue

        # Counterfactual A: Stricter threshold (1.5x)
        strict_params = ActivationParams(
            max_hops=QUERY_PARAMS.max_hops,
            decay_factor=QUERY_PARAMS.decay_factor,
            max_activated_nodes=QUERY_PARAMS.max_activated_nodes,
            timeout_ms=QUERY_PARAMS.timeout_ms,
            seed_top_k=QUERY_PARAMS.seed_top_k,
            min_seed_similarity=QUERY_PARAMS.min_seed_similarity,
            threshold_scale=QUERY_PARAMS.threshold_scale * 1.5,
        )

        try:
            strict_result = await spread_activation(
                pool, action_emb, action,
                params=strict_params,
                skip_plasticity=True,  # don't pollute real plasticity
            )
            strict_ids = {n.id for n in strict_result.activated_nodes}
            if outcome_id not in strict_ids:
                observations.append(SelfObservation(
                    label=(
                        f"I would not have predicted '{outcome_label}' with stricter thresholds — "
                        f"the refuted prediction could have been avoided"
                    ),
                    trigger='counterfactual_threshold',
                    data={
                        'prediction_id': pred['id'],
                        'outcome': outcome_label,
                        'counterfactual': 'stricter_threshold',
                        'would_have_avoided': True,
                    },
                ))
        except Exception:
            pass  # counterfactual replay is non-critical

        # Counterfactual B: Fewer hops
        if QUERY_PARAMS.max_hops > 2:
            shallow_params = ActivationParams(
                max_hops=QUERY_PARAMS.max_hops - 1,
                decay_factor=QUERY_PARAMS.decay_factor,
                max_activated_nodes=QUERY_PARAMS.max_activated_nodes,
                timeout_ms=QUERY_PARAMS.timeout_ms,
                seed_top_k=QUERY_PARAMS.seed_top_k,
                min_seed_similarity=QUERY_PARAMS.min_seed_similarity,
                threshold_scale=QUERY_PARAMS.threshold_scale,
            )

            try:
                shallow_result = await spread_activation(
                    pool, action_emb, action,
                    params=shallow_params,
                    skip_plasticity=True,
                )
                shallow_ids = {n.id for n in shallow_result.activated_nodes}
                if outcome_id not in shallow_ids:
                    observations.append(SelfObservation(
                        label=(
                            f"The refuted prediction '{outcome_label}' only appeared at deep hops — "
                            f"shallower reasoning would have avoided it"
                        ),
                        trigger='counterfactual_depth',
                        data={
                            'prediction_id': pred['id'],
                            'outcome': outcome_label,
                            'counterfactual': 'fewer_hops',
                            'would_have_avoided': True,
                        },
                    ))
            except Exception:
                pass

    if observations:
        await viz_emit('self_model.counterfactual', {
            'predictions_analyzed': len(refuted),
            'avoidable_mistakes': len(observations),
        })

    return observations


# ── Causal self-understanding ─────────────────────────────


async def synthesize_causal_self_understanding(
    pool: asyncpg.Pool,
    embedder: Any,
) -> list[dict]:
    """For each self_limitation, trace WHY it exists using structural causes.

    Attaches the factors to the assessment's `metadata` (keys `causal_factors`
    and `because`) — e.g. "only 12 edges in concept (sparse connectivity); avg LTP
    0.15 (weak connections); 3 edges with negative somatic markers (past
    failures)" — and format_self_context renders them alongside the label.

    The LABEL IS NOT TOUCHED. It used to be rewritten to "<label> BECAUSE:
    <factors>", which changed `normalized_label` — half the upsert key
    derive_assessments writes through — and so orphaned one assessment per cycle
    while growing the text without bound. See
    migrations/034_retire_orphaned_self_assessments.sql.

    This is the synthesis layer — it combines data from all other capabilities.
    """
    results = []

    # Find active limitations
    limitations = await pool.fetch("""
        SELECT id, label, source_ids
        FROM symbol_nodes
        WHERE node_type = 'self_limitation'
          AND NOT archived
          AND salience > 0.2
        -- `, id` is load-bearing: salience saturates at 1.0, so with more than
        -- LIMIT limitations tied the window would rotate between cycles and the
        -- stale-clause sweep below would strip and re-add `because` on a
        -- different subset each pass — churn the sweep itself introduced.
        ORDER BY salience DESC, id
        LIMIT 10
    """)

    # Clear any `because` on assessments this pass will NOT revisit. The write
    # path is bounded (LIMIT 10, salience > 0.2, must have a domain), so a
    # narrower clear would leave an obsolete mechanism attached to everything
    # outside that window — and format_self_context and self_node_evidence read
    # it regardless of how it got there.
    # detect_trends also writes `because` (a trend's magnitude), and both readers
    # accept it, so a trend that stops firing would otherwise keep asserting its
    # old delta. Trends are never in `limitations`, so they are always swept.
    _visiting = [l['id'] for l in limitations]
    try:
        await pool.execute(
            "UPDATE symbol_nodes "
            "SET metadata = (COALESCE(metadata, '{}'::jsonb) - 'because') "
            "                 - 'causal_factors', "
            "    updated_at = NOW() "
            "WHERE node_type IN ('self_limitation', 'self_trend') AND NOT archived "
            "  AND metadata ? 'because' AND NOT (id = ANY($1::bigint[]))",
            _visiting)
    except Exception as e:  # noqa: BLE001 — best-effort hygiene
        log.debug("stale causal-clause sweep failed: %s", e)

    for lim in limitations:
        source_ids = lim['source_ids'] if isinstance(lim['source_ids'], list) else json.loads(lim['source_ids'] or '[]')

        # Extract domain from source metadata
        domain = None
        for src in source_ids:
            if isinstance(src, dict) and 'domain' in src:
                domain = src['domain']
                break

        if not domain:
            # Sweep-exempt (it IS in `_visiting`) and returns before the in-loop
            # clear, so an existing clause here would be unremovable. Clear it on
            # the way past.
            await pool.execute(
                "UPDATE symbol_nodes "
                "SET metadata = (COALESCE(metadata, '{}'::jsonb) - 'because') "
                "                 - 'causal_factors', updated_at = NOW() "
                "WHERE id = $1 AND metadata ? 'because'",
                lim['id'])
            continue

        causal_factors = []

        # Factor 1: Edge sparsity
        edge_count = await pool.fetchval("""
            SELECT COUNT(*) FROM symbol_edges e
            JOIN symbol_nodes n ON n.id = e.source_id
            WHERE n.node_type = $1 AND NOT n.archived
        """, domain)
        if edge_count is not None and edge_count < 20:
            causal_factors.append(f"only {edge_count} edges in {domain} (sparse connectivity)")

        # Factor 2: Weak connections (low avg LTP)
        avg_ltp = await pool.fetchval("""
            SELECT AVG(e.ltp_score) FROM symbol_edges e
            JOIN symbol_nodes n ON n.id = e.source_id
            WHERE n.node_type = $1 AND NOT n.archived
        """, domain)
        if avg_ltp is not None and float(avg_ltp) < 0.2:
            causal_factors.append(f"avg LTP {float(avg_ltp):.2f} (weak connections)")

        # Factor 3: Negative somatic markers (if enabled)
        if config.settings.self_model_somatic_markers:
            neg_markers = await pool.fetchval("""
                SELECT COUNT(*) FROM symbol_edges e
                JOIN symbol_nodes n ON n.id = e.source_id
                WHERE n.node_type = $1 AND e.somatic_marker < -0.3
            """, domain)
            if neg_markers is not None and neg_markers > 2:
                causal_factors.append(f"{neg_markers} edges with negative somatic markers (past failures)")

        # Factor 4: Dead ends in recent traces (if enabled)
        if config.settings.self_model_gap_awareness:
            try:
                dead_end_count = await pool.fetchval("""
                    SELECT COUNT(*) FROM activation_traces
                    WHERE dead_end_count > 0
                      AND created_at > NOW() - INTERVAL '7 days'
                """)
                if dead_end_count is not None and dead_end_count > 5:
                    causal_factors.append(f"{dead_end_count} activation dead ends in last 7 days")
            except Exception:
                pass  # table may not exist

        # Factor 5: Low node count (coverage gap)
        node_count = await pool.fetchval("""
            SELECT COUNT(*) FROM symbol_nodes
            WHERE node_type = $1 AND NOT archived
        """, domain)
        if node_count is not None and node_count < 15:
            causal_factors.append(f"only {node_count} nodes of type {domain} (thin coverage)")

        if not causal_factors:
            # The factors that justified an earlier `because` no longer hold, so
            # CLEAR it rather than leaving the previous cycle's clause attached.
            # It is rendered into the agent's prompt and into hypothesis seed
            # text, and an obsolete mechanism asserted indefinitely is worse than
            # none — it is the "self-reference without falsification" failure this
            # whole remediation is about.
            await pool.execute(
                "UPDATE symbol_nodes "
                "SET metadata = (COALESCE(metadata, '{}'::jsonb) - 'because') "
                "                 - 'causal_factors', "
                "    updated_at = NOW() "
                "WHERE id = $1 AND metadata ? 'because'",
                lim['id'])
            continue

        # The causal factors are EVIDENCE, and evidence does not belong in the
        # identity.
        #
        # This used to rewrite the node's label to "<label> BECAUSE: <factors>",
        # which broke the assessment's identity in two compounding ways:
        #
        #   1. `normalized_label` is half the upsert key derive_assessments uses,
        #      so rewriting it ORPHANED the node. The next cycle found no match,
        #      inserted a fresh "I struggle with X predictions", and enrichment
        #      orphaned that one too. Observed live: 1 canonical row at
        #      groundedness 11 alongside 11 abandoned rows each stuck at 1 — one
        #      orphan per enrichment cycle, and `groundedness` (how often the
        #      agent has re-observed this about itself) rendered meaningless.
        #   2. It appended to a label that MIGHT ALREADY carry a BECAUSE clause,
        #      so the text grew every cycle. The worst live label contained 24 of
        #      them, and those labels are what seed hypothesis generation and get
        #      surfaced into the agent's own prompt.
        #
        # The factors are kept — they are exactly what makes the introspective
        # hypotheses mechanistic and useful (31.7% of output; see the remediation
        # plan §6.6). They now live in `metadata`, updated in place, so the
        # assessment has a stable identity WITH current evidence attached.
        because_clause = "; ".join(causal_factors)
        enriched_source = json.dumps([{
            "tier": "self_model",
            "causal_factors": causal_factors,
            "domain": domain,
        }])
        causal_meta = json.dumps({
            "causal_factors": causal_factors,
            "because": because_clause,
            "domain": domain,
            "synthesized_at": datetime.now(timezone.utc).isoformat(),
        })

        # label / normalized_label / embedding are LEFT ALONE: the identity is
        # stable, so the upsert key keeps matching and there is no collision to
        # guard against any more (the previous UniqueViolationError handler
        # existed only because this rewrote the key).
        await pool.execute("""
            UPDATE symbol_nodes
            -- Replace rather than append, for the same reason as the assessment
            -- upsert: a stable identity means this row is updated forever.
            SET source_ids = $2::jsonb,
                metadata = COALESCE(metadata, '{}'::jsonb) || $3::jsonb,
                salience = LEAST(1.0, salience + 0.05),
                updated_at = NOW()
            WHERE id = $1
        """,
            lim['id'],
            enriched_source,
            causal_meta,
        )

        results.append({
            'limitation_id': lim['id'],
            'domain': domain,
            'causal_factors': causal_factors,
            # The label is unchanged now; callers that want the prose read
            # `because` (also persisted to the node's metadata).
            'label': lim['label'],
            'because': because_clause,
        })

        log.info("Causal self-understanding: '%s' → %d factors",
                domain, len(causal_factors))

    if results:
        await viz_emit('self_model.causal_understanding', {
            'limitations_analyzed': len(limitations),
            'enriched': len(results),
            'total_factors': sum(len(r['causal_factors']) for r in results),
        })

    return results


# ── LLM context formatting ───────────────────────────────────


# Hysteresis band above limitation_threshold: a negative prediction belief is only flipped once accuracy
# has clearly recovered past lim_thr + this margin, so a domain hovering at the boundary (where derive
# re-creates the negative just below lim_thr) doesn't churn flip↔recreate every observe cycle.
_REALITY_TEST_FLIP_MARGIN = 0.1

_PRED_OFTEN_WRONG_RE = re.compile(r"predictions about (.+?) are often wrong", re.IGNORECASE)
_PRED_STRUGGLE_RE = re.compile(r"struggle with (.+?) prediction", re.IGNORECASE)


def _extract_pred_domain(label: str) -> str | None:
    """The domain a negative prediction-accuracy self-belief is about, from its label. Returns the raw
    domain text ("concept", "property") or None if the label isn't a negative prediction belief."""
    m = _PRED_OFTEN_WRONG_RE.search(label or "") or _PRED_STRUGGLE_RE.search(label or "")
    return m.group(1).strip() if m else None


async def reality_test_prediction_beliefs(pool, embedder, domain_accuracy: dict) -> dict:
    """Phase E backstop: reality-test negative prediction self-beliefs against the live outcome ledger and
    FLIP the contradicted ones to a calibrated positive.

    The producer only writes prediction-accuracy beliefs at the extremes (<limitation_threshold → "often
    wrong"; >=capability_threshold → "reliable"), keyed by structural identity. So three classes of stale
    NEGATIVE belief never get corrected: (1) a belief that recovered into the neutral 0.3–0.7 band (no emit
    at all); (2) pre-identity-fix LEGACY ORPHANS whose normalized_label baked in an accuracy value, so the
    producer's upsert never matches them; (3) PROMOTED self_limitations ("I struggle with X predictions").
    This sweep finds every non-archived negative prediction belief, reads the domain's CURRENT resolved
    accuracy, and if the belief is contradicted (accuracy >= limitation_threshold) archives it and asserts
    one calibrated-positive canonical in its place ("reliable" at >=capability_threshold, else "mostly
    sound (N%)"). Run AFTER derive_assessments, which already self-heals the canonical row for a
    >=capability_threshold domain (same structural identity → idempotent here).

    Conservative: a domain with NO current resolved evidence (absent from domain_accuracy) is left alone —
    we never erase a belief we can't currently test. Flag-gated; returns {archived, flipped}."""
    if not config.settings.self_model_reality_test_enabled:
        return {"archived": 0, "flipped": 0}
    lim_thr = float(config.settings.self_model_limitation_threshold)
    cap_thr = float(config.settings.self_model_capability_threshold)
    # Hysteresis: derive_assessments creates "often wrong" strictly BELOW lim_thr, so flip only once
    # accuracy has CLEARED lim_thr by a margin — otherwise a domain hovering at the boundary would churn
    # (derive re-creates the negative at <lim_thr, the backstop archives it just above, every cycle).
    flip_floor = lim_thr + _REALITY_TEST_FLIP_MARGIN
    try:
        rows = await pool.fetch("""
            SELECT id, label, normalized_label FROM symbol_nodes
            WHERE node_type IN ('self_observation', 'self_limitation') AND NOT archived
              AND (label ILIKE 'My predictions about%are often wrong%'
                   OR label ILIKE '%struggle with%prediction%')
        """)
    except Exception as e:  # noqa: BLE001 — a backstop must never break the observe cycle
        log.debug("reality_test: belief scan failed: %s", e)
        return {"archived": 0, "flipped": 0}
    # Group contradicted negatives per domain. Prediction-accuracy beliefs are TYPE-scoped (the producer
    # only derives them from node-type domain_accuracy), but exclude any cluster-scoped identity defensively
    # so a concept-cluster that happens to share a node_type's name can't be flipped against type accuracy.
    by_domain: dict[str, dict] = {}
    for r in rows:
        if ':cluster:' in (r["normalized_label"] or ""):
            continue
        domain = _extract_pred_domain(r["label"])
        if not domain:
            continue
        acc = (domain_accuracy.get(domain) or {}).get("accuracy")
        if acc is None:               # no current resolved evidence → leave the belief untested
            continue
        if acc >= flip_floor:         # clearly recovered → it is no longer "often wrong"
            d = by_domain.setdefault(domain, {"acc": 0.0, "nodes": []})
            d["acc"] = max(d["acc"], float(acc))
            d["nodes"].append((int(r["id"]), r["normalized_label"] or ""))
    archived = flipped = 0
    # Asymmetric mortality (b): the STRONG "reliable" assertion requires SUSTAINED evidence when armed —
    # a recovered domain with few resolved predictions flips only to the hedged "mostly sound (N%)", so a
    # lucky streak can't inflate the self-model. Off → current wording (reliable at acc >= cap_thr).
    _asym = config.settings.self_model_asymmetric_mortality
    _sustain_floor = int(config.settings.self_model_positive_sustained_evidence)
    for domain, info in by_domain.items():
        acc = info["acc"]
        pos_ident = self_identity('prediction_accuracy', domain, SCOPE_TYPE)
        _dom = domain_accuracy.get(domain) or {}
        _resolved = int(_dom.get("confirmed") or 0) + int(_dom.get("refuted") or 0)
        _sustained = (not _asym) or _resolved >= _sustain_floor
        label = (f"My predictions about {domain} are reliable"
                 if (acc >= cap_thr and _sustained) else
                 f"My predictions about {domain} are mostly sound ({round(acc * 100)}%)")
        # Build the positive FIRST (embed can fail) and UPSERT it BEFORE archiving, so a failure never
        # leaves a domain with its negative archived and no positive. The upsert FLIPS the canonical
        # accuracy row in place when one with pos_ident exists (so we must NOT also archive that row).
        try:
            embedding = embedder.embed(label)
        except Exception as e:  # noqa: BLE001 — can't build the positive → leave the negatives intact
            log.debug("reality_test: embed for %s failed, leaving beliefs as-is: %s", domain, e)
            continue
        try:
            await pool.execute("""
                INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding,
                                          groundedness, source_ids, salience)
                VALUES ($1, 'self_observation', $2, $3::vector, 1, $4::jsonb, $5)
                ON CONFLICT (normalized_label, node_type) WHERE NOT archived DO UPDATE SET
                    label = $1, embedding = $3::vector,
                    -- Refresh provenance + clear stale evidence: an in-place flip of the canonical row
                    -- must drop its old source_ids (trigger='prediction_failure' would otherwise get it
                    -- re-promoted to a limitation) and its metadata 'because' (a failure rationale must
                    -- not render on a positive). $4 carries the reality-tested provenance (no failure trigger).
                    source_ids = $4::jsonb, metadata = '{}'::jsonb,
                    salience = GREATEST(symbol_nodes.salience, $5),
                    archived = false, updated_at = NOW()
            """, label, pos_ident, json.dumps(embedding),
                json.dumps([{"tier": "self_model", "domain": domain, "scope": SCOPE_TYPE,
                             "reality_tested": True, "accuracy": round(acc, 3)}]),
                float(min(1.0, acc)))
        except Exception as e:  # noqa: BLE001 — upsert failed → leave negatives for a retry next cycle
            log.debug("reality_test: positive assert for %s failed: %s", domain, e)
            continue
        flipped += 1
        # Archive the OTHER negatives (legacy orphans + the 'struggle' skill limitation) — but NOT the
        # canonical accuracy row the upsert just flipped in place (same normalized_label as pos_ident).
        stale_ids = [nid for nid, nlab in info["nodes"] if nlab != pos_ident]
        if stale_ids:
            try:
                # Re-check identity in the UPDATE (not just the stale SELECT snapshot): if a concurrent
                # identity backfill rekeyed one of these rows to pos_ident after our scan, the upsert
                # above flipped it in place — so NEVER archive a row that now carries pos_ident.
                res = await pool.execute(
                    "UPDATE symbol_nodes SET archived = true, salience = 0, updated_at = NOW() "
                    "WHERE id = ANY($1::bigint[]) AND normalized_label <> $2::text", stale_ids, pos_ident)
                try:
                    archived += int((res or "UPDATE 0").split()[-1])
                except (ValueError, IndexError):
                    archived += len(stale_ids)
            except Exception as e:  # noqa: BLE001 — positive is in place; orphans retried next cycle
                log.debug("reality_test: archive for %s failed: %s", domain, e)
    if archived or flipped:
        log.info("Self-model reality-test: flipped %d domain(s) to a calibrated positive, archived %d "
                 "stale negative belief(s)", flipped, archived)
    return {"archived": archived, "flipped": flipped}


async def emit_coverage_gap_curiosity(limitations: list, already_emitted: set | None = None) -> set:
    """Facet 5b (anchored-identity Phase B): wire the dead self_coverage→curiosity feed.

    Each SPARSE coverage region is a knowledge gap; emit `self_model.coverage_gap` carrying
    `region=<domain>` so the existing (previously emitter-less) `_NOVELTY_FEEDS` entry mints a
    region-keyed novelty concern → acquisition/exploration pressure on "I'm sparse about X". Sparse
    coverage assessments are the `self_coverage` entries in `limitations` (dense coverage lands in
    `capabilities`). The concern's ref_key is `region`, so `region=<domain>` is the active target for BOTH
    scopes (`scope` rides along only for observability). A SCOPE_TYPE gap's domain is a world node_type, so
    its novelty concern activates that label rather than re-selecting nodes of that type — valid curiosity
    pressure, but coarser than the type-reactivation path; precise type routing would need a node_type-keyed
    feed in drive_registry and is a deliberate follow-up, NOT part of wiring this feed.

    Emit ONLY NEWLY-sparse regions — those not in `already_emitted` (the prior cycle's sparse set). The
    novelty concern has no backoff and the explore actuator doesn't itself add nodes, so re-emitting a
    STANDING gap every observe cycle would churn mint→explore→discharge→re-mint (the same
    re-run-without-state-change pathology we avoid elsewhere). A region emits once when it first turns
    sparse, and again only if it fills and later re-opens. Still capped at 5/cycle (flood guard).

    Flag-gated: OFF → no emit, returns an EMPTY set (no tracking carried while off — so a later arming sees
    the then-current gaps as fresh and emits them, and a region that resolves while off leaves no stale
    membership behind). ON → returns the sparse-region set to carry to the next cycle."""
    if not config.settings.self_coverage_curiosity_enabled:
        return set()
    current = {a.domain for a in (limitations or []) if getattr(a, "node_type", None) == 'self_coverage'}
    prev = already_emitted or set()
    fresh = [a for a in (limitations or [])
             if getattr(a, "node_type", None) == 'self_coverage' and a.domain not in prev]
    emitted = fresh[:5]
    for gap in emitted:
        await drive_emit('self_model.coverage_gap', {
            'region': gap.domain, 'scope': gap.scope, 'confidence': round(gap.confidence, 3),
        })
    if fresh:
        log.info("Self-model: %d newly-sparse coverage gap(s) → curiosity (%d emitted; %d still-standing)",
                 len(fresh), len(emitted), len(current & prev))
    # Carry forward only: standing gaps still sparse (keep them suppressed) + the ones we just emitted.
    # Overflow beyond the cap is deliberately NOT retained, so it counts as fresh next cycle and rotates
    # in — the cap throttles per-cycle volume without permanently dropping a gap.
    return (prev & current) | {g.domain for g in emitted}


async def format_self_context(
    pool: asyncpg.Pool,
    activated_node_ids: list[int],
) -> str:
    """Format self-model context for LLM injection.

    Only surfaces self-assessments relevant to the activated subgraph
    (domain overlap check).
    """
    if not activated_node_ids:
        return ""

    # Find domains of activated nodes
    domain_rows = await pool.fetch("""
        SELECT DISTINCT node_type FROM symbol_nodes
        WHERE id = ANY($1::bigint[]) AND NOT archived
    """, activated_node_ids)
    domains = {r['node_type'] for r in domain_rows}

    if not domains:
        return ""

    # Find self-model nodes with edges to these domains
    self_nodes = await pool.fetch("""
        SELECT n.label, n.node_type, n.salience, n.groundedness,
               n.metadata->>'because' AS because
        FROM symbol_nodes n
        JOIN symbol_edges e ON e.source_id = n.id
        JOIN symbol_nodes t ON t.id = e.target_id
        WHERE n.node_type IN ('self_capability', 'self_limitation', 'self_coverage', 'self_trend')
          AND NOT n.archived
          AND n.salience > 0.2
          AND t.node_type = ANY($1::text[])
          AND e.edge_type IN ('self_capable_of', 'self_limited_by', 'self_covers',
                               'self_improves_at', 'self_degrades_at')
        ORDER BY n.salience DESC
        LIMIT 8
    """, list(domains))

    if not self_nodes:
        return ""

    lines = ["=== Self-Assessment ===", "Based on my self-observation:"]
    for n in self_nodes:
        confidence_note = f" (confidence: {n['salience']:.0%})" if n['salience'] < 0.8 else ""
        # The synthesized causal factors live in metadata now the label is a
        # stable identity. They MUST still be rendered: they are the mechanistic
        # substance ("avg LTP 0.13 (weak connections); 2336 activation dead ends")
        # that makes this agent's introspective hypotheses useful rather than
        # vague. Moving them out of the label without reading them back here would
        # have quietly cost the capability the identity fix exists to protect.
        _because = (n["because"] or "").strip()
        # Migration 034 deliberately leaves a legacy ' BECAUSE:'-bearing orphan
        # alone when it has no canonical twin. Appending to one would re-create
        # the chained text this whole change removed, at render time.
        _detail = (f" BECAUSE: {_because}"
                   if _because and " BECAUSE:" not in (n["label"] or "") else "")
        lines.append(f"- {n['label']}{_detail}{confidence_note}")

    return "\n".join(lines)


# ── Plugin class ──────────────────────────────────────────────


class SelfModelPlugin:
    """Cognitive self-model plugin for nmem-sym.

    Observes system behavior, builds persistent capability assessments,
    and surfaces self-knowledge during reasoning.
    """

    def __init__(self, graph: "SymbolGraph"):
        self._graph = graph
        self._drives: DriveAccumulator | None = None
        self._bridge_stats: Any = None
        # T001: kept so _observe can push the freshly-collected stats back into
        # interoception's cache on the dreamstate cadence. Read lazily (the
        # emotion facade may be absent, disabled, or built after this handle).
        self._bridge: Any = None
        # Facet 5b: sparse-coverage regions emitted last observe cycle, so a STANDING gap isn't
        # re-minted every cycle (only newly-sparse regions emit a coverage_gap). In-memory by design —
        # a restart re-emits each still-sparse region once, which is harmless.
        self._coverage_regions_emitted: set = set()

    async def setup(self):
        """Create tables if needed (idempotent)."""
        await self._graph.pool.execute(SNAPSHOTS_TABLE_SQL)
        log.info("Self-model: tables ready")

    def register_dreamstate(self, bridge: "SymbolBridge"):
        """Register as a post-dreamstate hook."""
        bridge.register_post_dreamstate(
            "self_model_observe",
            self._observe,
            depends_on="prediction_ground",
        )
        self._bridge_stats = bridge.stats
        self._bridge = bridge  # T001: interoception cache refresh in _observe
        if hasattr(bridge, '_drives') and bridge._drives:
            self._drives = bridge._drives
            # Register tick handler for attention pattern logging
            if config.settings.self_model_attention_patterns:
                self._drives.on_tick(self._log_drive_tick)
        log.info("Self-model: registered dreamstate hook (depends_on prediction_ground)")

    def _log_drive_tick(self, drive_state: dict, fired_drive: str | None):
        """Log drive state to drive_history table (called synchronously from tick).

        Since this is called from a sync context, we fire-and-forget the DB write.
        """
        import asyncio
        pool = self._graph.pool

        async def _write():
            try:
                # Log each drive's state
                for name, state in drive_state.items():
                    await pool.execute("""
                        INSERT INTO drive_history (drive_name, pressure, fired, competing)
                        VALUES ($1, $2, $3, $4::jsonb)
                    """,
                        name,
                        state.get('pressure', 0.0),
                        name == fired_drive if fired_drive else False,
                        json.dumps({k: v.get('pressure', 0) for k, v in drive_state.items() if k != name}),
                    )
            except Exception as e:
                log.debug("Drive history write failed: %s", e)

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_write())
        except RuntimeError:
            log.debug("Drive history: no event loop available (tick from non-async context)")

    async def _observe(self) -> SelfObservationStats:
        """Run one self-observation cycle."""
        start = time.monotonic()
        pool = self._graph.pool
        result = SelfObservationStats()

        # Step 1: Collect stats
        stats = await collect_stats(pool, self._bridge_stats)

        # Step 1b (T001): feed the freshly-collected stats back into
        # interoception's cache. Without this the interoceptor's _cached_stats
        # stays empty and prediction_accuracy / hypothesis_hit_rate read their
        # neutral defaults (0.5 / 0.2) forever, baking a constant bias into
        # every valence and freezing the honesty-metric suite. This is the
        # "refreshed on dreamstate" cadence the cache documents. procedures
        # .match_rate is deliberately still absent from `stats` (see T002).
        # Lazy + guarded: emotion may be disabled or the facade not yet built.
        try:
            emotion = getattr(self._bridge, "_emotion", None)
            interoceptor = getattr(emotion, "_interoceptor", None)
            if interoceptor is not None:
                interoceptor.update_cached_stats(stats)
        except Exception as e:  # noqa: BLE001 — a cache refresh must never break observation
            log.debug("Interoception stats refresh skipped: %s", e)

        # Step 2: Store snapshot
        previous = await pool.fetchrow("""
            SELECT snapshot_data FROM self_model_snapshots
            ORDER BY created_at DESC LIMIT 1
        """)
        previous_data = None
        if previous:
            previous_data = previous['snapshot_data'] if isinstance(previous['snapshot_data'], dict) else json.loads(previous['snapshot_data'])

        # Owner-label the snapshot so the agent-facing evolution read can scope to its own history on a
        # shared graph (parallels symbol_episodes.owner_agent). Best-effort via the bridge; "" (→ NULL)
        # when no bridge/owner, which the read treats as not-own and skips. The observe pipeline above
        # (previous-snapshot diff, detect_trends) is unchanged — correct on a single-agent DB; its
        # shared-DB owner-scoping is a separate concern, not this read's.
        _owner = ""
        try:
            _bridge = getattr(self, "_bridge", None)
            if _bridge is not None and hasattr(_bridge, "effective_owner"):
                _owner = _bridge.effective_owner() or ""
        except Exception:  # noqa: BLE001 — owner probe is best-effort; never break observation
            _owner = ""
        snapshot_row = await pool.fetchrow("""
            INSERT INTO self_model_snapshots (snapshot_data, owner_agent)
            VALUES ($1::jsonb, $2)
            RETURNING id
        """, json.dumps(stats), _owner or None)
        result.snapshot_id = snapshot_row['id']

        # Step 3: Record freeform observations
        observations = await record_observations(
            pool, stats, self._graph.embedder, previous_data,
        )
        result.observations_recorded = len(observations)

        # Step 4: Promote observation clusters to typed nodes
        promotions = await promote_observations(pool)
        result.observations_promoted = len(promotions)

        # Step 5: Derive capabilities and limitations
        capabilities, limitations = await derive_assessments(pool, stats, self._graph.embedder)
        result.capabilities_derived = len(capabilities)
        result.limitations_derived = len(limitations)

        # Step 5b (Phase E): reality-test negative prediction beliefs against the live ledger and flip the
        # contradicted ones to a calibrated positive. AFTER derive (which self-heals the canonical row for
        # a now-reliable domain); this catches orphans, promoted limitations, and neutral-zone-stranded
        # beliefs derive can't reach. Flag-gated + fail-open.
        await reality_test_prediction_beliefs(pool, self._graph.embedder, stats.get('domain_accuracy', {}))

        # Step 6: Detect trends
        trends = await detect_trends(pool, self._graph.embedder)
        result.trends_detected = len(trends)

        # Step 6b: Analyze somatic markers (if enabled)
        if config.settings.self_model_somatic_markers:
            somatic_obs = await analyze_somatic_markers(pool)
            result.observations_recorded += len(somatic_obs)

        # Step 6c: Analyze attention patterns (if enabled)
        if config.settings.self_model_attention_patterns:
            attention_obs = await analyze_attention_patterns(pool)
            result.observations_recorded += len(attention_obs)

            # Self-correcting feedback: inject pressure into neglected drives
            if self._drives:
                for obs in attention_obs:
                    if obs.trigger == 'attention_neglect':
                        neglected = obs.data.get('drive', '')
                        if neglected:
                            self._drives.inject_pressure(
                                neglected, 0.15,
                                f"self-model: {neglected} neglected despite pressure",
                            )

            # Per-concern neglect (#4): a *specific* problem that keeps recurring
            # but never gets acted on. Boost it so it can win the arbiter.
            if self._drives is not None and self._drives.concerns is not None:
                import time as _t
                concern_obs = analyze_concern_neglect(self._drives.concerns, _t.time())
                result.observations_recorded += len(concern_obs)
                for obs in concern_obs:
                    drive = self._drives.drives.get(obs.data['drive'])
                    if drive is not None:
                        self._drives.concerns.boost(
                            obs.data['key'], config.settings.concern_neglect_boost,
                            drive.params.max_pressure,
                        )
                        log.info("Self-model: boosting neglected concern '%s'",
                                 obs.data['key'])

        # Step 6c-ii: Reliability dimension (0.9.0) — chronic obligation breaches
        # are a self-observed limitation; nudge competence to try harder.
        if config.settings.obligations_enabled:
            reliability_obs = await analyze_reliability(pool)
            result.observations_recorded += len(reliability_obs)
            if reliability_obs and self._drives is not None:
                self._drives.inject_pressure(
                    'competence', 0.2,
                    "self-model: low reliability to requestors")

        # Step 6d: Analyze agent perception (if enabled)
        if config.settings.self_model_agent_perception:
            agent_obs = await analyze_agent_profiles(pool, self._graph.embedder)
            result.observations_recorded += len(agent_obs)

        # Step 7: Apply plasticity to self-edges
        await apply_self_plasticity(pool, stats)

        # Step 8: Drive modulation
        if self._drives:
            for lim in limitations:
                if lim.is_new:
                    self._drives.inject_pressure(
                        'competence', 0.2,
                        f"self-model: discovered limitation in {lim.domain}",
                    )
            for cap in capabilities:
                if cap.is_new:
                    self._drives.inject_pressure(
                        'competence', -0.05,
                        f"self-model: confirmed capability in {cap.domain}",
                    )

        # Step 8b: Counterfactual self-reflection (if enabled)
        counterfactual_obs = []
        if config.settings.self_model_counterfactual:
            counterfactual_obs = await run_counterfactual_analysis(pool, self._graph)
            result.observations_recorded += len(counterfactual_obs)

        # Step 8c: Causal self-understanding (if enabled — synthesis layer)
        causal_results = []
        if config.settings.self_model_causal_self:
            causal_results = await synthesize_causal_self_understanding(pool, self._graph.embedder)

        # Step 9: Update snapshot with derived data
        await pool.execute("""
            UPDATE self_model_snapshots
            SET capabilities = $1::jsonb,
                limitations = $2::jsonb,
                observations = $3::jsonb
            WHERE id = $4
        """,
            json.dumps([{'label': c.label, 'domain': c.domain, 'confidence': c.confidence} for c in capabilities]),
            json.dumps([{'label': l.label, 'domain': l.domain, 'confidence': l.confidence} for l in limitations]),
            json.dumps([{'label': o.label, 'trigger': o.trigger} for o in observations]),
            result.snapshot_id,
        )

        # Step 10: Emit viz events
        result.elapsed_ms = (time.monotonic() - start) * 1000
        await viz_emit('self_model.observed', {
            'snapshot_id': result.snapshot_id,
            'observations': result.observations_recorded,
            'promotions': result.observations_promoted,
            'capabilities': result.capabilities_derived,
            'limitations': result.limitations_derived,
            'trends': result.trends_detected,
            'elapsed_ms': round(result.elapsed_ms, 1),
        })
        # Emit drive-system events per category (one per cycle, not per
        # capability — same batching rationale as dreamstate.hypothesis).
        # EVENT_PRESSURE_MAP entries fire once each, so a cycle that
        # discovered 5 capabilities reduces competence pressure once,
        # not five times.
        # §6.4/competence-contract INTAKE: carry the NAMED capabilities (label/domain/confidence),
        # not just a count, so the competence drive can bind a target-specific concern / standing-
        # pressure projection per weak capability (the count alone can't name a target — the reason
        # self_model.limitation_discovered never minted a competence concern). ADDITIVE: 'count' is
        # kept, still ONE event/cycle, so the EVENT_PRESSURE_MAP diffuse delta fires once as before;
        # the per-capability list is consumed only by the (flag-gated) contract. Bounded to keep the
        # event small.
        def _cap_payload(items):
            return [{'label': a.label, 'domain': a.domain, 'confidence': round(a.confidence, 3)}
                    for a in items[:20]]
        if result.capabilities_derived > 0:
            await drive_emit('self_model.capability_discovered', {
                'count': result.capabilities_derived,
                'capabilities': _cap_payload(capabilities),
            })
        if result.limitations_derived > 0:
            await drive_emit('self_model.limitation_discovered', {
                'count': result.limitations_derived,
                'capabilities': _cap_payload(limitations),
            })
        # Facet 5b (anchored-identity Phase B): self_coverage → curiosity (flag-gated, fail-open).
        # Carry the prior cycle's sparse-region set so only NEWLY-sparse gaps emit (no standing-gap churn).
        self._coverage_regions_emitted = await emit_coverage_gap_curiosity(
            limitations, self._coverage_regions_emitted)

        log.info(
            "Self-model: %d observations, %d promoted, %d capabilities, "
            "%d limitations, %d trends (%.0fms)",
            result.observations_recorded, result.observations_promoted,
            result.capabilities_derived, result.limitations_derived,
            result.trends_detected, result.elapsed_ms,
        )

        return result

    async def get_self_context(self, activated_node_ids: list[int]) -> str:
        """Get self-model context for LLM injection."""
        return await format_self_context(self._graph.pool, activated_node_ids)


async def self_model_stats(pool: asyncpg.Pool) -> dict:
    """Return self-model statistics."""
    obs_count = await pool.fetchval(
        "SELECT count(*) FROM symbol_nodes WHERE node_type = 'self_observation' AND NOT archived"
    )
    cap_count = await pool.fetchval(
        "SELECT count(*) FROM symbol_nodes WHERE node_type = 'self_capability' AND NOT archived"
    )
    lim_count = await pool.fetchval(
        "SELECT count(*) FROM symbol_nodes WHERE node_type = 'self_limitation' AND NOT archived"
    )
    trend_count = await pool.fetchval(
        "SELECT count(*) FROM symbol_nodes WHERE node_type = 'self_trend' AND NOT archived"
    )
    cov_count = await pool.fetchval(
        "SELECT count(*) FROM symbol_nodes WHERE node_type = 'self_coverage' AND NOT archived"
    )
    snapshots = await pool.fetchval("SELECT count(*) FROM self_model_snapshots")

    return {
        'observations': obs_count,
        'capabilities': cap_count,
        'limitations': lim_count,
        'trends': trend_count,
        'coverage': cov_count,
        'total_self_nodes': obs_count + cap_count + lim_count + trend_count + cov_count,
        'snapshots': snapshots,
    }
