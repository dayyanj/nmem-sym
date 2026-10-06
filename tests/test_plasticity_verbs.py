"""Curated plasticity — the deliberate verbs (deprioritise_path / inhibit / consolidate / mark_foundational).

House-style mock pool (routes by SQL substring). The load-bearing assertions: each WEAKENING verb
FAIL-CLOSES on a foundational target (raises FoundationalRefusal BEFORE any mutation), and the happy path
dispatches to the reused graph mechanism (apply_ltd / merge_nodes / suspended_until / set_identity_anchor).
"""
import pytest

from nmem_sym import plasticity_verbs as pv
from nmem_sym.plasticity_verbs import FoundationalRefusal
from nmem_sym.graph import normalize_label

pytestmark = pytest.mark.asyncio


class Pool:
    """Routes fetchrow/fetch/execute by SQL substring. ``nodes`` maps normalized-label → (id, foundational);
    ``foundational`` is the id-set that foundational_node_ids returns; ``edges`` is the edge SELECT result."""
    def __init__(self, *, nodes=None, multi=None, foundational=None, edges=None, merge_guard=False,
                 self_guard=False, self_nodes=None):
        self.nodes = nodes or {}
        self.multi = multi or {}     # normalized-label → [ids] (duplicate same-label nodes)
        self.foundational = set(foundational or [])
        self.edges = edges if edges is not None else []
        self.merge_guard = merge_guard
        self.self_guard = self_guard  # merge_nodes self-model structural guard result (node_type LIKE 'self%')
        self.self_nodes = set(self_nodes or [])  # ids self_model_node_ids returns (the consolidate precheck)
        self.execute_calls = []

    async def fetchrow(self, sql, *args):
        # Checked first: the merge_nodes guard SELECTs bool_or(is_foundational) (+ a self node_type
        # clause), so match it before the by-label lookup below.
        if "bool_or(is_foundational)" in sql:           # merge_nodes guard (foundational + self-model)
            return {"f": self.merge_guard, "s": self.self_guard}
        if "normalized_label" in sql:
            v = self.nodes.get(args[0])
            return {"id": v[0], "is_foundational": v[1]} if v else None
        if "ORDER BY groundedness DESC, id ASC LIMIT 1" in sql:  # consolidate keeper pick
            return {"id": min(args[0])}
        return None

    async def fetch(self, sql, *args):
        if "node_type LIKE 'self%'" in sql:             # self_model_node_ids (consolidate precheck)
            return [{"id": i} for i in args[0] if i in self.self_nodes]
        if "AND is_foundational" in sql:                # foundational_node_ids
            return [{"id": i} for i in args[0] if i in self.foundational]
        if "SELECT id FROM symbol_nodes" in sql and "normalized_label" in sql:  # _resolve_all_nodes
            lbl = args[0]
            if lbl in self.multi:
                return [{"id": i} for i in self.multi[lbl]]
            v = self.nodes.get(lbl)
            return [{"id": v[0]}] if v else []
        if "FROM symbol_edges" in sql and "source_id" in sql:   # edges between the node sets
            return self.edges
        return []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))
        return "UPDATE 1"


def _n(label):
    return normalize_label(label)


# ── deprioritise_path ──────────────────────────────────────────────────────────────

async def test_deprioritise_happy_path_applies_ltd():
    pool = Pool(nodes={_n("a"): (1, False), _n("b"): (2, False)},
                edges=[{"id": 10, "source_id": 1, "target_id": 2},
                       {"id": 11, "source_id": 1, "target_id": 2}])
    r = await pv.deprioritise_path(pool, "a", "b")
    assert r["ok"] and r["weakened"] == 2 and r["edge_ids"] == [10, 11]
    # apply_ltd ran with cause='deliberate' (its UPDATE symbol_edges, cause is the last arg)
    ltd = [c for c in pool.execute_calls if "UPDATE symbol_edges" in c[0] and "ltd_score" in c[0]]
    assert ltd and ltd[0][1][-1] == "deliberate"


async def test_deprioritise_matches_edge_on_non_top_duplicate_node():
    # Regression (Agent_T's auth:web_fetch→Blocked): 'blocked' has 3 duplicate nodes; the real edge
    # connects the LOWER-groundedness 482, not the top 875. The verb must consider ALL same-label nodes,
    # not just the highest-groundedness one (the old _resolve_node LIMIT 1 reported a phantom no_edge).
    pool = Pool(multi={_n("auth:web_fetch"): [481], _n("blocked"): [875, 723, 482]},
                edges=[{"id": 640, "source_id": 481, "target_id": 482}])
    r = await pv.deprioritise_path(pool, "auth:web_fetch", "Blocked")
    assert r["ok"] and r["edge_ids"] == [640]


async def test_deprioritise_fail_closed_on_foundational():
    # foundational check now runs on the ACTUAL matched-edge endpoints (id 1 is on the edge and pinned)
    pool = Pool(nodes={_n("me"): (1, True), _n("b"): (2, False)}, foundational={1},
                edges=[{"id": 10, "source_id": 1, "target_id": 2}])
    with pytest.raises(FoundationalRefusal):
        await pv.deprioritise_path(pool, "me", "b")
    assert pool.execute_calls == []          # refused BEFORE any weakening


async def test_deprioritise_unresolved_or_no_edge():
    missing = await pv.deprioritise_path(Pool(nodes={_n("a"): (1, False)}), "a", "ghost")
    assert not missing["ok"] and missing["reason"] == "unresolved"
    no_edge = await pv.deprioritise_path(
        Pool(nodes={_n("a"): (1, False), _n("b"): (2, False)}, edges=[]), "a", "b")
    assert not no_edge["ok"] and no_edge["reason"] == "no_edge"


# ── inhibit ────────────────────────────────────────────────────────────────────────

async def test_inhibit_suspends_concern():
    pool = Pool()
    r = await pv.inhibit(pool, "social:relational_thread:x", hours=6, owner="agent_m")
    assert r["ok"] and r["matched"] == 1
    sql, args = pool.execute_calls[0]
    assert "UPDATE symbol_concerns SET suspended_until" in sql and "owner_agent = $3" in sql
    assert args[0] == "social:relational_thread:x" and args[2] == "agent_m"
    assert args[1] > 0    # a future epoch


# ── consolidate ────────────────────────────────────────────────────────────────────

async def test_consolidate_merges_non_foundational():
    pool = Pool(nodes={_n("x1"): (1, False), _n("x2"): (2, False)})
    r = await pv.consolidate(pool, ["x1", "x2"])
    assert r["ok"] and r["keeper"] == 1 and r["merged"] == [2]
    # merge_nodes ran (its rewire UPDATEs on symbol_edges appear in execute_calls)
    assert any("source_id = $1" in c[0] for c in pool.execute_calls)


async def test_consolidate_fail_closed_on_foundational():
    pool = Pool(nodes={_n("x1"): (1, False), _n("id"): (2, True)}, foundational={2})
    with pytest.raises(FoundationalRefusal):
        await pv.consolidate(pool, ["x1", "id"])
    assert pool.execute_calls == []


async def test_consolidate_needs_two():
    r = await pv.consolidate(Pool(nodes={_n("x1"): (1, False)}), ["x1", "ghost"])
    assert not r["ok"] and r["reason"] == "need_2_nodes"


async def test_merge_nodes_refuses_self_model_node():
    # Under foundational_self_requires_anchor a DERIVED self node is no longer foundational, but
    # merge_nodes must still refuse it structurally (node_type LIKE 'self%') so entity resolution can
    # never collapse two distinct self-assessments by prose similarity.
    from nmem_sym import cluster
    pool = Pool(self_guard=True)   # neither side foundational; one is a self-model node
    await cluster.merge_nodes(pool, keep_id=1, remove_id=2, dry_run=False)
    assert pool.execute_calls == []   # bailed before any rewire UPDATE


async def test_consolidate_fail_closed_on_self_model():
    # Companion to the merge_nodes guard: consolidate must REFUSE a self-model node up front (not
    # silently no-op in merge_nodes and report a merge that didn't happen). Independent of the
    # foundational flag — self nodes have their own dedup path.
    pool = Pool(nodes={_n("c1"): (1, False), _n("c2"): (2, False)}, self_nodes={2})
    with pytest.raises(FoundationalRefusal):
        await pv.consolidate(pool, ["c1", "c2"])
    assert pool.execute_calls == []


# ── mark_foundational ──────────────────────────────────────────────────────────────

async def test_mark_foundational_pins():
    pool = Pool(nodes={_n("my name"): (7, False)})
    r = await pv.mark_foundational(pool, label="my name", pinned=True)
    assert r["ok"] and r["node_id"] == 7 and r["pinned"] is True
    sql, args = pool.execute_calls[0]
    assert "is_identity_anchor = $2" in sql and args[0] == 7 and args[1] is True


async def test_mark_foundational_unresolved():
    r = await pv.mark_foundational(Pool(), label="nope")
    assert not r["ok"] and r["reason"] == "unresolved"
