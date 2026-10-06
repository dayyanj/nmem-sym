"""Curated plasticity — the deliberate weight verbs (docs/integrated-agency-plasticity-design.md).

The agent-facing GRAPH MUTATIONS behind the plasticity tools: ``deprioritise_path`` / ``inhibit`` /
``consolidate`` / ``mark_foundational``. Each is a DELIBERATE, gated act — "refining a landscape"
(distinct from ``give_up``'s "abandoning a direction"). Every WEAKENING verb asserts the foundational
precondition FAIL-CLOSED (immutability is a *precondition of the verb*, not merely a
decay-loop skip) — it refuses to touch an identity / self-model / pinned node BEFORE acting. The graph
mechanisms are reused verbatim: :func:`plasticity.apply_ltd`, :func:`cluster.merge_nodes`, the concern
``suspended_until`` field (T078), and :func:`foundational.set_identity_anchor`.

These are pure ``pool``-level coroutines; the agent-facing ``Action`` wrappers (gated MUTATING, in
``nmem.agent_core.plasticity_tools``) call them and translate a :class:`FoundationalRefusal` into a clear
tool result.
"""
from __future__ import annotations

import logging
import time

from nmem_sym.foundational import foundational_node_ids, self_model_node_ids, set_identity_anchor
from nmem_sym.graph import normalize_label

log = logging.getLogger(__name__)


class FoundationalRefusal(Exception):
    """A deliberate weakening/merge verb refused because a target is FOUNDATIONAL (fail-closed)."""


async def _resolve_node(pool, label: str):
    """Resolve a concept label to its live node → ``(id, is_foundational)`` or None. Highest-groundedness
    wins on a normalized-label collision; archived nodes are ignored."""
    norm = normalize_label(label or "")
    if not norm:
        return None
    row = await pool.fetchrow(
        """SELECT id, is_foundational FROM symbol_nodes
            WHERE normalized_label = $1 AND NOT archived
            ORDER BY groundedness DESC, id ASC LIMIT 1""",
        norm)
    return (int(row["id"]), bool(row["is_foundational"])) if row else None


async def _resolve_all_nodes(pool, label: str) -> list[int]:
    """Resolve a concept label to ALL live nodes sharing its normalized label → their ids
    (highest-groundedness first). A label often maps to SEVERAL nodes (e.g. repeated ``Blocked``
    concepts), and an edge may connect ANY of them — so a path verb must consider the whole set, not
    just the top node (else it reports ``no_edge`` while ``graph_path`` traverses a real edge to a
    different same-label instance). Archived nodes are ignored."""
    norm = normalize_label(label or "")
    if not norm:
        return []
    rows = await pool.fetch(
        """SELECT id FROM symbol_nodes
            WHERE normalized_label = $1 AND NOT archived
            ORDER BY groundedness DESC, id ASC""",
        norm)
    return [int(r["id"]) for r in rows]


async def deprioritise_path(pool, from_label: str, to_label: str, *, relation: str | None = None,
                            strength: float | None = None) -> dict:
    """DE-WEIGHT the edge(s) connecting two concepts — the agent acting on its own futility evidence
    ("this way of doing X keeps failing"). FAIL-CLOSED if either endpoint is foundational. Applies
    ``apply_ltd(cause='deliberate')``; the edge recovers naturally via LTP on genuine re-use."""
    from_ids = await _resolve_all_nodes(pool, from_label)
    to_ids = await _resolve_all_nodes(pool, to_label)
    if not from_ids or not to_ids:
        return {"ok": False, "reason": "unresolved", "from": from_label, "to": to_label}
    args: list = [from_ids, to_ids]
    sql = ("SELECT id, source_id, target_id FROM symbol_edges "
           "WHERE ((source_id = ANY($1::bigint[]) AND target_id = ANY($2::bigint[])) "
           "OR (source_id = ANY($2::bigint[]) AND target_id = ANY($1::bigint[])))")
    if relation:
        sql += " AND edge_type = $3"
        args.append(relation)
    rows = await pool.fetch(sql, *args)
    if not rows:
        return {"ok": False, "reason": "no_edge", "from": from_label, "to": to_label}
    # Fail-closed on the ACTUAL endpoints of the matched edges (not merely the top-groundedness pair):
    # refuse iff a node truly on a to-be-weakened edge is foundational.
    endpoint_ids = {int(r["source_id"]) for r in rows} | {int(r["target_id"]) for r in rows}
    found = await foundational_node_ids(pool, list(endpoint_ids))
    if found:
        raise FoundationalRefusal(
            f"'{from_label}' / '{to_label}' connects via a foundational (identity/self-model/pinned) "
            f"node (ids {sorted(found)}) — deprioritise refuses to weaken it.")
    edge_ids = [int(r["id"]) for r in rows]
    from nmem_sym.plasticity import apply_ltd
    await apply_ltd(pool, edge_ids, strength=strength, cause="deliberate")
    log.info("[plasticity_verbs] deprioritise %r→%r: %d edge(s) weakened", from_label, to_label, len(edge_ids))
    return {"ok": True, "weakened": len(edge_ids), "from": from_label, "to": to_label, "edge_ids": edge_ids}


async def inhibit(pool, concern_key: str, *, hours: float = 6.0, owner: str | None = None) -> dict:
    """Temporally SUPPRESS a dead-end line of pursuit: suspend a concern for ``hours`` (the T078
    ``suspended_until`` mechanism — the same lever used to calm the T131 fixation). Reversible: it
    re-arms at expiry, and new evidence/reciprocation clears it early via the existing paths. A concern
    is a transient pressure, not a memory node, so there is no foundational check here."""
    until = time.time() + max(0.0, float(hours)) * 3600.0
    if owner is not None:
        res = await pool.execute(
            "UPDATE symbol_concerns SET suspended_until = $2 WHERE key = $1 AND owner_agent = $3",
            concern_key, until, owner)
    else:
        res = await pool.execute(
            "UPDATE symbol_concerns SET suspended_until = $2 WHERE key = $1", concern_key, until)
    n = int(res.rsplit(" ", 1)[-1]) if res else 0
    log.info("[plasticity_verbs] inhibit concern %r for %.1fh (matched %d)", concern_key, hours, n)
    return {"ok": n > 0, "concern_key": concern_key, "suspended_hours": hours, "matched": n}


async def consolidate(pool, labels: list[str], *, dry_run: bool = False) -> dict:
    """Merge 2+ concept nodes the agent judges to be the SAME thing into one durable node (keeper =
    highest groundedness) via the existing non-destructive :func:`cluster.merge_nodes` (soft-archive +
    ``merged_into``). FAIL-CLOSED if ANY node in the set is foundational."""
    resolved: list[tuple[str, int]] = []
    missing: list[str] = []
    for lbl in labels or []:
        r = await _resolve_node(pool, lbl)
        if r:
            resolved.append((lbl, r[0]))
        else:
            missing.append(lbl)
    if len(resolved) < 2:
        return {"ok": False, "reason": "need_2_nodes",
                "resolved": [nid for _, nid in resolved], "missing": missing}
    ids = [nid for _, nid in resolved]
    # Fail-closed on foundational OR self-model nodes. The self-model check is independent of the
    # foundational flag: under `foundational_self_requires_anchor` a derived self node is no longer
    # foundational, but cluster.merge_nodes still refuses it structurally — so without this precheck
    # consolidate would report a merge that silently no-op'd. The self-model has its own dedup path.
    found = await foundational_node_ids(pool, ids) | await self_model_node_ids(pool, ids)
    if found:
        raise FoundationalRefusal(
            f"the set includes a foundational (identity/self-model/pinned) node (ids {sorted(found)}) — "
            f"consolidate refuses to merge it.")
    krow = await pool.fetchrow(
        "SELECT id FROM symbol_nodes WHERE id = ANY($1::bigint[]) ORDER BY groundedness DESC, id ASC LIMIT 1",
        ids)
    keeper = int(krow["id"])
    from nmem_sym.cluster import merge_nodes
    merged: list[int] = []
    for nid in ids:
        if nid == keeper:
            continue
        await merge_nodes(pool, keep_id=keeper, remove_id=nid, dry_run=dry_run)
        merged.append(nid)
    log.info("[plasticity_verbs] consolidate %d nodes → keeper %d", len(ids), keeper)
    return {"ok": True, "keeper": keeper, "merged": merged, "missing": missing}


async def mark_foundational(pool, *, label: str | None = None, node_id: int | None = None,
                            pinned: bool = True) -> dict:
    """The explicit PIN: mark (or unmark) a node as an identity anchor → foundational (immutable). This
    is the lever that lets an agent DECIDE which of its memories are foundational.
    Resolve by ``node_id`` or ``label``."""
    nid = node_id
    if nid is None and label:
        r = await _resolve_node(pool, label)
        nid = r[0] if r else None
    if nid is None:
        return {"ok": False, "reason": "unresolved", "label": label}
    ok = await set_identity_anchor(pool, int(nid), pinned=bool(pinned))
    log.info("[plasticity_verbs] mark_foundational node=%s pinned=%s ok=%s", nid, pinned, ok)
    return {"ok": ok, "node_id": int(nid), "pinned": bool(pinned)}
