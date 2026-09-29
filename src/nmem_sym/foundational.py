"""Foundational / heuristic guardrail for curated plasticity (docs/integrated-agency-plasticity-design.md).

Michelle (the R&D agent) asked for deliberate control over her own cognitive weight — decay a futile
path, inhibit a dead end, consolidate a cluster — gated by a principle of structural integrity:
**foundational** memory (identity / self-model / operator-pinned) is IMMUTABLE, while **heuristic**
memory stays decayable. "Re-evaluate importance, never rewrite history."

This module owns the guardrail: the DERIVED ``is_foundational`` predicate (the single source of truth
the decay/re-weight guards read) and the explicit ``is_identity_anchor`` pin that feeds it. Foundational
is computed from GRAPH-NATIVE signals only (the nmem prose axes origin/record_type live in a different
store and aren't on ``symbol_nodes``):

    is_foundational = is_identity_anchor  OR  node_type ∈ SELF_NODE_TYPES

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

# The self-model node types are the graph-native "who I am" pillar of foundational (Michelle's "core
# self-model"). Materialised once as a list for the ANY($1) binds below.
_SELF_TYPES: list[str] = sorted(SELF_NODE_TYPES)


def foundational_guard_enabled() -> bool:
    """Whether the flag-gated derivation runs. The guards themselves are always applied, but read a
    column that stays FALSE everywhere until this arms — so OFF is byte-identical."""
    return bool(getattr(config.settings, "foundational_guard_enabled", False))


async def recompute_foundational(pool) -> int:
    """Recompute the DERIVED ``is_foundational`` for every node: ``is_identity_anchor OR node_type ∈
    SELF_NODE_TYPES``. The single source of truth; idempotent (only writes rows whose derived value
    actually changed). Returns the number of rows changed. Run in the dreamstate maintenance tail when
    the guard flag is on — this is what MARKS nodes; the guards only PROTECT what's marked."""
    result = await pool.execute(
        """
        UPDATE symbol_nodes
           SET is_foundational = (is_identity_anchor OR node_type = ANY($1)),
               updated_at = NOW()
         WHERE is_foundational IS DISTINCT FROM (is_identity_anchor OR node_type = ANY($1))
        """,
        _SELF_TYPES,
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


async def decay_by_disuse(pool) -> int:
    """Curated plasticity Phase 2 — autonomous LTD-by-DISUSE. ``traversal_count`` is bumped on every
    activation but was never fed into decay (the "recorded but never acted on" gap Michelle named). This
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
               is_foundational = ($2 OR node_type = ANY($3)),
               updated_at = NOW()
         WHERE id = $1
        """,
        int(node_id), bool(pinned), _SELF_TYPES,
    )
    return bool(result and result.rsplit(" ", 1)[-1] != "0")
