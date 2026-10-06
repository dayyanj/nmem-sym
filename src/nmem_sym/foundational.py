"""Foundational / heuristic guardrail for curated plasticity (docs/integrated-agency-plasticity-design.md).

Deliberate control over the agent's own cognitive weight — decay a futile
path, inhibit a dead end, consolidate a cluster — gated by a principle of structural integrity:
**foundational** memory (identity / self-model / operator-pinned) is IMMUTABLE, while **heuristic**
memory stays decayable. "Re-evaluate importance, never rewrite history."

This module owns the guardrail: the DERIVED ``is_foundational`` predicate (the single source of truth
the decay/re-weight guards read) and the explicit ``is_identity_anchor`` pin that feeds it. Foundational
is computed from GRAPH-NATIVE signals only (the nmem prose axes origin/record_type live in a different
store and aren't on ``symbol_nodes``):

    is_foundational = is_identity_anchor  OR  node_type ∈ SELF_NODE_TYPES

When ``NMEM_SYM_FOUNDATIONAL_SELF_REQUIRES_ANCHOR`` is armed the by-type pillar is dropped and the
derivation collapses to ``is_foundational = is_identity_anchor`` — making DERIVED self-assessments MORTAL
(decay/LTD/merge-eligible, self-correcting against fresh evidence) while genuine identity is kept by an
explicit pin. See :func:`_derivation_self_types`.

Only WEAKENING is exempted — a foundational edge still LTP-strengthens (apply_ltp is untouched); only
apply_ltd / decay_salience / merge_nodes skip it. The derivation is flag-gated
(``NMEM_SYM_FOUNDATIONAL_GUARD_ENABLED``, default OFF): the guards are always-applied but read a flag
that is FALSE everywhere until the derivation runs, so the system is byte-identical until armed.
"""
from __future__ import annotations

import logging

from nmem_sym import config
from nmem_sym.self_model import SELF_NODE_TYPES

log = logging.getLogger(__name__)

# The self-model node types are the graph-native "who I am" pillar of foundational (the core
# self-model). Materialised once as a list for the ANY($1) binds below.
_SELF_TYPES: list[str] = sorted(SELF_NODE_TYPES)


def foundational_guard_enabled() -> bool:
    """Whether the flag-gated derivation runs. The guards themselves are always applied, but read a
    column that stays FALSE everywhere until this arms — so OFF is byte-identical."""
    return bool(getattr(config.settings, "foundational_guard_enabled", False))


def _derivation_self_types() -> list[str]:
    """The self node_types that confer foundational status BY TYPE. Normally the whole self-model (the
    graph-native 'who I am' pillar). When ``foundational_self_requires_anchor`` is armed, DERIVED
    self-assessments are MORTAL — only an explicit identity anchor protects a node — so this collapses to
    the empty list and the derivation becomes ``is_foundational = is_identity_anchor``. An auto-generated
    assessment then decays / self-corrects against fresh evidence instead of outliving it; a genuinely
    load-bearing self-belief is kept by pinning it (``set_identity_anchor`` / the ``mark_foundational``
    verb)."""
    if bool(getattr(config.settings, "foundational_self_requires_anchor", False)):
        return []
    return _SELF_TYPES


async def recompute_foundational(pool) -> int:
    """Recompute the DERIVED ``is_foundational`` for every node: ``is_identity_anchor OR node_type ∈
    SELF_NODE_TYPES``. The single source of truth; idempotent (only writes rows whose derived value
    actually changed). Returns the number of rows changed. Run in the dreamstate maintenance tail when
    the guard flag is on — this is what MARKS nodes; the guards only PROTECT what's marked."""
    self_types = _derivation_self_types()
    # `::text[]` cast is load-bearing: when the mortality flag is armed `self_types` is [], and asyncpg
    # cannot infer the element type of an empty array for a bare `ANY($1)` — the cast pins it to text[]
    # so the empty-set case ("no node_type confers foundational") binds cleanly.
    result = await pool.execute(
        """
        UPDATE symbol_nodes
           SET is_foundational = (is_identity_anchor OR node_type = ANY($1::text[])),
               updated_at = NOW()
         WHERE is_foundational IS DISTINCT FROM (is_identity_anchor OR node_type = ANY($1::text[]))
        """,
        self_types,
    )
    n = int(result.split()[-1]) if result else 0
    if n:
        log.info("[foundational] recomputed is_foundational: %d node(s) changed", n)
    return n


async def foundational_node_ids(pool, node_ids) -> set[int]:
    """Which of ``node_ids`` are foundational — the reusable predicate the deliberate verbs assert as a
    FAIL-CLOSED precondition before weakening/merging. Empty set on empty/invalid input."""
    ids = [int(n) for n in (node_ids or []) if n is not None]
    if not ids:
        return set()
    rows = await pool.fetch(
        "SELECT id FROM symbol_nodes WHERE id = ANY($1) AND is_foundational", ids)
    return {int(r["id"]) for r in rows}


async def self_model_node_ids(pool, node_ids) -> set[int]:
    """Which of ``node_ids`` are SELF-MODEL nodes (node_type LIKE 'self%'). Mirrors
    :func:`foundational_node_ids` so a verb can fail-closed on the self-model independently of the
    foundational flag: under ``foundational_self_requires_anchor`` a derived self node is no longer
    foundational, but the deliberate verbs (e.g. ``consolidate``) must still refuse it — the self-model
    has its OWN dedup path and must never be entity-merged by prose similarity. Empty set on empty input."""
    ids = [int(n) for n in (node_ids or []) if n is not None]
    if not ids:
        return set()
    rows = await pool.fetch(
        "SELECT id FROM symbol_nodes WHERE id = ANY($1) AND node_type LIKE 'self%'", ids)
    return {int(r["id"]) for r in rows}


async def decay_by_disuse(pool) -> int:
    """Curated plasticity Phase 2 — autonomous LTD-by-DISUSE. ``traversal_count`` is bumped on every
    activation but was never fed into decay (the "recorded but never acted on" gap). This
    weakens edges that are rarely-used AND long-idle: ``traversal_count ≤ disuse_traversal_floor`` AND
    (``last_traversed`` older than ``disuse_min_idle_days`` OR never traversed). Bounded per cycle. It
    calls :func:`plasticity.apply_ltd` with ``cause='disuse'`` — which ALREADY exempts foundational edges
    — so the guardrail is respected automatically (no extra filter needed here). Returns edges weakened."""
    from nmem_sym.plasticity import apply_ltd
    s = config.settings
    rows = await pool.fetch(
        """
        SELECT id FROM symbol_edges
         WHERE traversal_count <= $1
           AND (last_traversed IS NULL OR last_traversed < NOW() - make_interval(days => $2))
           AND weight > $3
         ORDER BY COALESCE(last_traversed, '-infinity'::timestamptz) ASC
         LIMIT $4
        """,
        int(s.disuse_traversal_floor), int(s.disuse_min_idle_days),
        float(config.LTD_WEIGHT_FLOOR), int(s.disuse_decay_max_per_cycle),
    )
    edge_ids = [int(r["id"]) for r in rows]
    if not edge_ids:
        return 0
    await apply_ltd(pool, edge_ids, cause="disuse")   # apply_ltd's WHERE drops foundational edges
    log.info("[foundational] disuse decay: %d low-traversal idle edge(s) weakened", len(edge_ids))
    return len(edge_ids)


async def set_identity_anchor(pool, node_id: int, pinned: bool = True) -> bool:
    """Set (or clear) the explicit sticky pin on a node AND refresh its derived ``is_foundational`` in
    the same write, so the guard takes effect immediately without waiting for the next derivation pass.
    Returns True if the node existed. Backs the ``mark_foundational`` agent verb — the lever that lets an
    agent DECIDE which of its memories are immutable."""
    result = await pool.execute(
        """
        UPDATE symbol_nodes
           SET is_identity_anchor = $2,
               is_foundational = ($2 OR node_type = ANY($3::text[])),
               updated_at = NOW()
         WHERE id = $1
        """,
        int(node_id), bool(pinned), _derivation_self_types(),
    )
    return bool(result and result.rsplit(" ", 1)[-1] != "0")
