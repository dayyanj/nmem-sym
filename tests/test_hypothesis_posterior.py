"""
A4 — joint posterior over competing hypotheses.

Competing hypotheses previously held independent evidence scores. A4 maintains a
shared, normalised `posterior` (softmax of evidence_score) over each hypothesis's
competing set, re-normalised whenever any member gets evidence — the A=.54/B=.31/
C=.15 distribution that experiment-selection-by-discrimination (Slice C) needs.
Gated by NMEM_SYM_HYPOTHESIS_POSTERIOR (off → posterior stays NULL, no extra queries).
"""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym import hypothesis as _hyp_mod
from nmem_sym.bridge import SymbolBridge
from nmem_sym.hypothesis import (
    _softmax,
    recompute_exclusivity_posteriors,
    select_discriminating_experiment,
)
from tests.test_bridge import make_mock_graph


# ── _softmax: pure, numerically stable ───────────────────────────

def test_softmax_sums_to_one_and_orders():
    p = _softmax({1: 2.0, 2: 1.0, 3: 0.0}, 1.0)
    assert sum(p.values()) == pytest.approx(1.0)
    assert p[1] > p[2] > p[3]


def test_softmax_equal_scores_uniform():
    p = _softmax({1: 0.5, 2: 0.5, 3: 0.5}, 1.0)
    for v in p.values():
        assert v == pytest.approx(1 / 3)


def test_softmax_handles_negatives_and_large():
    p = _softmax({1: -5.0, 2: 100.0}, 1.0)      # no overflow (max-subtraction)
    assert sum(p.values()) == pytest.approx(1.0)
    assert p[2] > p[1]


def test_softmax_temperature_flattens():
    peaky = _softmax({1: 2.0, 2: 0.0}, 0.5)     # low T → peaky
    flat = _softmax({1: 2.0, 2: 0.0}, 5.0)      # high T → flatter
    assert peaky[1] > flat[1]
    assert flat[1] > 0.5                         # still favours the higher score


def test_softmax_empty():
    assert _softmax({}, 1.0) == {}


def test_softmax_nonpositive_temperature_falls_back_to_one():
    assert _softmax({1: 1.0, 2: 0.0}, 0.0) == pytest.approx(
        _softmax({1: 1.0, 2: 0.0}, 1.0))


# ── recompute_exclusivity_posteriors: partition into disjoint exclusive groups ─

class _PartitionPool:
    """Models the T015 partition recompute: the speculative-competitive-rows
    fetch, exclusive_group/judged writes, the has-posterior fetch, and posterior
    writes. `judged=True` + a preset `group` exercises the cached path.

    nodes: {id: {status, score, competes:[ids], judged:bool, group:int|None, post}}
    """

    def __init__(self, nodes):
        self.nodes = nodes
        self.updates = []       # (id, posterior)
        self.null_ids = []
        self.group_writes = []  # (id, group_key)
        self.attempted = []     # ids stamped on a FAILED partition attempt
        self.sqls = []          # every execute SQL (for shape assertions)
        self._seq = 1000        # sequence starts ABOVE any hard-coded stale key

    def _row(self, i):
        n = self.nodes[i]
        return {"id": i, "description": "d", "evidence_score": n["score"],
                "competes_with": n["competes"],
                "exclusivity_judged": n.get("judged", True),
                "exclusive_group": n.get("group")}

    async def fetch(self, sql, *args):
        if "nextval" in sql:                        # one unique key per group
            out = []
            for _ in range(args[0]):
                self._seq += 1
                out.append({"k": self._seq})
            return out
        if "competes_with" in sql and "exclusive_group" in sql:
            if "= ANY" in sql:                      # referenced-endpoint fetch
                return [self._row(i) for i in args[0]
                        if i in self.nodes and self.nodes[i]["status"] == "speculative"]
            return [self._row(i) for i, n in self.nodes.items()   # main rows
                    if n["status"] == "speculative"
                    and (n.get("competes") or n.get("group") is not None)]
        if "posterior IS NOT NULL" in sql:
            return [{"id": i} for i, n in self.nodes.items()
                    if n.get("post") is not None]
        return []

    async def execute(self, sql, *args):
        self.sqls.append(sql)
        if "exclusive_group = v.grp" in sql:        # set-based partition assign (+clears posterior)
            ids, keys = args[0], args[1]
            for i, g in zip(ids, keys):
                self.group_writes.append((i, g))
                if i in self.nodes:
                    self.nodes[i]["group"] = g
                    self.nodes[i]["judged"] = True
                    self.nodes[i]["post"] = None        # cleared atomically with the re-key
        elif "posterior = NULL" in sql:             # standalone clear
            self.null_ids.extend(args[0] if isinstance(args[0], list) else [args[0]])
        elif "SET posterior = $2" in sql:
            self.updates.append((args[0], args[1]))
        elif "exclusivity_attempted_at = NOW()" in sql:   # FAILED-attempt stamp only
            self.attempted.extend(args[0])


def _c(score, competes, *, judged=False, group=None, post=None, status="speculative"):
    return {"status": status, "score": score, "competes": list(competes),
            "judged": judged, "group": group, "post": post}


def _enable_llm(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "vllm_backends", ["http://b"])
    monkeypatch.setattr(sym_config.settings, "vllm_model", "m")
    monkeypatch.setattr(sym_config.settings,
                        "hypothesis_supersession_requires_exclusivity", True)


@pytest.mark.asyncio
async def test_recompute_partitions_then_normalises_per_group(monkeypatch):
    """3 competing claims partitioned into {1,2} exclusive + {3} compatible: the
    exclusive pair shares a softmax; the compatible singleton gets NO posterior."""
    _enable_llm(monkeypatch)
    async def fake_partition(backends, model, claims):
        return [[1, 2], [3]]
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [2, 3], judged=False),
        2: _c(1.0, [1, 3], judged=False),
        3: _c(0.0, [1, 2], judged=False),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    posts = dict(pool.updates)
    assert set(posts) == {1, 2}                       # only the exclusive group
    assert posts[1] + posts[2] == pytest.approx(1.0)
    assert posts[1] > posts[2]
    gw = dict(pool.group_writes)
    assert gw[1] == gw[2], "the exclusive pair shares one (unique) group key"
    assert gw[3] != gw[1], "the compatible singleton is a DIFFERENT group"


@pytest.mark.asyncio
async def test_recompute_non_transitive_not_forced_to_compete(monkeypatch):
    """The whole point of the partition: A and C, both merely exclusive with B,
    are placed in SEPARATE groups by the partition, so they never compete."""
    _enable_llm(monkeypatch)
    async def fake_partition(backends, model, claims):
        return [[1, 2], [3]]        # {A,B} exclusive; C compatible with both
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [2, 3], judged=False),   # A
        2: _c(1.0, [1, 3], judged=False),   # B
        3: _c(5.0, [1, 2], judged=False),   # C — high evidence, must NOT sway A/B
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    posts = dict(pool.updates)
    assert set(posts) == {1, 2}
    # A/B posteriors depend only on their own evidence, not C's.
    for k, v in _softmax({1: 2.0, 2: 1.0}, 1.0).items():
        assert posts[k] == pytest.approx(v)


@pytest.mark.asyncio
async def test_recompute_cached_group_survives_bridge_resolution(monkeypatch):
    """Codex: a compatible bridge A connected B and C (cached exclusive group
    {B,C}); B and C have empty competes_with (one-sided). After A resolves, B and
    C must still be fetched (they have a group key) and keep their posteriors."""
    async def boom(*a, **k):
        raise AssertionError("cached group must not re-partition")
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", boom)
    pool = _PartitionPool({
        2: _c(2.0, [], judged=True, group=100),   # empty competes_with, cached group 100
        3: _c(1.0, [], judged=True, group=100),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    posts = dict(pool.updates)
    assert set(posts) == {2, 3} and posts[2] + posts[3] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_recompute_newcomer_repartitions_full_exclusive_group(monkeypatch):
    """Codex: cached exclusive group {1,3} spans two topical components (bridge
    resolved). A newcomer 4 joining only 1 must re-partition the FULL group
    {1,3,4}, not sever 3."""
    _enable_llm(monkeypatch)
    seen = []
    async def fake_partition(backends, model, claims):
        seen.append(sorted(c["id"] for c in claims))
        return [[c["id"] for c in claims]]        # all one exclusive group
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [4], judged=True, group=100),          # cached group 100, now competes with 4
        3: _c(1.0, [], judged=True, group=100),           # cached group 100, no topical link left
        4: _c(0.5, [1], judged=False),                    # newcomer joins 1
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert seen == [[1, 3, 4]], "the whole exclusive group is re-partitioned together"
    assert set(dict(pool.updates)) == {1, 3, 4}


@pytest.mark.asyncio
async def test_recompute_cached_partition_no_llm(monkeypatch):
    """A fully-judged component reuses stored exclusive_group without any LLM."""
    async def boom(*a, **k):
        raise AssertionError("must not partition a cached component")
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", boom)
    pool = _PartitionPool({
        1: _c(2.0, [2], judged=True, group=1),
        2: _c(1.0, [1], judged=True, group=1),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    posts = dict(pool.updates)
    assert set(posts) == {1, 2} and posts[1] + posts[2] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_recompute_repartitions_judged_but_ungrouped(monkeypatch):
    """Upgrade state (038→039): rows judged=True but exclusive_group=None must be
    RE-partitioned, not treated as cached, else their posteriors stay NULL
    forever (codex)."""
    _enable_llm(monkeypatch)
    calls = []
    async def fake_partition(backends, model, claims):
        calls.append(1)
        return [[c["id"] for c in claims]]
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [2], judged=True, group=None),   # judged but ungrouped
        2: _c(1.0, [1], judged=True, group=None),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert calls == [1], "judged+ungrouped component must be re-partitioned"
    assert set(dict(pool.updates)) == {1, 2}


@pytest.mark.asyncio
async def test_recompute_singleton_group_gets_no_posterior(monkeypatch):
    _enable_llm(monkeypatch)
    async def fake_partition(backends, model, claims):
        return [[1], [2]]            # both compatible → two singleton groups
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [2], judged=False, post=0.5),
        2: _c(1.0, [1], judged=False, post=0.5),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert pool.updates == []                          # no positive posterior for singletons
    # cleared atomically by the re-key (post → None), not left stale.
    assert pool.nodes[1]["post"] is None and pool.nodes[2]["post"] is None


@pytest.mark.asyncio
async def test_recompute_no_llm_leaves_null(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "vllm_backends", [])
    monkeypatch.setattr(sym_config.settings, "vllm_model", "")
    pool = _PartitionPool({
        1: _c(2.0, [2], judged=False), 2: _c(1.0, [1], judged=False),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert pool.updates == []


@pytest.mark.asyncio
async def test_recompute_partition_failure_leaves_unjudged(monkeypatch):
    _enable_llm(monkeypatch)
    async def fail(*a, **k):
        return None                 # oversize / bad response / error
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fail)
    pool = _PartitionPool({
        1: _c(2.0, [2], judged=False), 2: _c(1.0, [1], judged=False),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert pool.updates == []
    assert pool.group_writes == []          # nothing cached → retry next pass
    assert set(pool.attempted) == {1, 2}    # but the attempt IS stamped (rotation)


@pytest.mark.asyncio
async def test_recompute_partition_assignment_is_atomic_set_based(monkeypatch):
    """A whole component's group assignment is ONE set-based UPDATE (unnest), so a
    mid-write failure can't leave a permanently-cached mixed partition (codex)."""
    _enable_llm(monkeypatch)
    async def fake_partition(backends, model, claims):
        return [[c["id"] for c in claims]]
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [2], judged=False), 2: _c(1.0, [1], judged=False),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assign_sqls = [s for s in pool.sqls if "exclusive_group = v.grp" in s]
    assert len(assign_sqls) == 1, "one set-based UPDATE per component (not per member)"
    assert "unnest($1::bigint[])" in assign_sqls[0]
    assert "posterior = NULL" in assign_sqls[0], "old posterior cleared atomically with the re-key"


@pytest.mark.asyncio
async def test_recompute_clears_legacy_posterior(monkeypatch):
    """A row with a stale posterior but no exclusive competition is cleared."""
    monkeypatch.setattr(sym_config.settings, "vllm_backends", [])
    monkeypatch.setattr(sym_config.settings, "vllm_model", "")
    pool = _PartitionPool({5: _c(1.0, [6], judged=False, post=0.9)})
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert pool.null_ids == [5]
    assert pool.updates == []


@pytest.mark.asyncio
async def test_recompute_bounds_partition_calls_without_budget(monkeypatch):
    """Codex P1: no explicit budget (bridge reconcile) → partition calls are
    still capped at the config cap (one call per component)."""
    _enable_llm(monkeypatch)
    monkeypatch.setattr(sym_config.settings,
                        "hypothesis_supersession_llm_max_per_cycle", 2)
    calls = []
    async def fake_partition(backends, model, claims):
        calls.append(1)
        return [[c["id"]] for c in claims]      # all singletons
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    # 4 independent 2-member components, each unjudged → 4 would-be calls, cap 2
    nodes = {}
    for base in (1, 3, 5, 7):
        nodes[base] = _c(1.0, [base + 1], judged=False)
        nodes[base + 1] = _c(1.0, [base], judged=False)
    pool = _PartitionPool(nodes)
    await recompute_exclusivity_posteriors(pool, temperature=1.0)   # no budget
    assert len(calls) == 2, "partition bounded to the cap even without a budget"


@pytest.mark.asyncio
async def test_recompute_stale_group_key_not_merged_across_components(monkeypatch):
    """Codex: a stale cached group key (left after a split) must NOT merge a
    survivor into a freshly-partitioned group with the same key elsewhere —
    normalisation is scoped WITHIN each competition component."""
    _enable_llm(monkeypatch)
    async def fake_partition(backends, model, claims):
        return [[c["id"] for c in claims]]      # all exclusive → one group, key=min
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [4], judged=False),          # component {1,4} → re-partitions → group 1
        4: _c(1.0, [1], judged=False),
        3: _c(1.0, [2], judged=True, group=1),  # stale group 1; its competitor 2 is gone → alone
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    posts = dict(pool.updates)
    assert set(posts) == {1, 4}, "the exclusive pair"
    assert 3 not in posts, "the stale-group-1 singleton must not join {1,4}"


@pytest.mark.asyncio
async def test_recompute_oversize_component_preserves_budget(monkeypatch):
    """Codex: an oversize component makes NO LLM call, so it must not consume the
    budget a valid component needs."""
    _enable_llm(monkeypatch)
    monkeypatch.setattr(sym_config.settings,
                        "hypothesis_supersession_llm_max_per_cycle", 1)
    calls = []
    async def fake_partition(backends, model, claims):
        calls.append(len(claims))
        return [[c["id"] for c in claims]]
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    nodes = {}
    big = list(range(1, _hyp_mod._PARTITION_MAX_CLAIMS + 2))     # oversize component
    for i in big:
        nodes[i] = _c(1.0, [x for x in big if x != i], judged=False)
    b1, b2 = 1000, 1001                                          # a valid 2-member component
    nodes[b1] = _c(2.0, [b2], judged=False)
    nodes[b2] = _c(1.0, [b1], judged=False)
    pool = _PartitionPool(nodes)
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert calls == [2], "only the valid component is partitioned; oversize charged nothing"
    assert set(dict(pool.updates)) == {b1, b2}


@pytest.mark.asyncio
async def test_recompute_partitions_regardless_of_supersession_flag(monkeypatch):
    """Codex: posterior partitioning is independent of the supersede-all flag."""
    monkeypatch.setattr(sym_config.settings, "vllm_backends", ["http://b"])
    monkeypatch.setattr(sym_config.settings, "vllm_model", "m")
    monkeypatch.setattr(sym_config.settings,
                        "hypothesis_supersession_requires_exclusivity", False)
    async def fake_partition(backends, model, claims):
        return [[c["id"] for c in claims]]
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool = _PartitionPool({
        1: _c(2.0, [2], judged=False), 2: _c(1.0, [1], judged=False),
    })
    await recompute_exclusivity_posteriors(pool, temperature=1.0)
    assert set(dict(pool.updates)) == {1, 2}


@pytest.mark.asyncio
async def test_recompute_serialized_no_overlap(monkeypatch):
    """Codex: two overlapping recomputes must not interleave partition work —
    the lock keeps at most one in flight so an older write can't clobber a newer
    partition."""
    _enable_llm(monkeypatch)
    active = {"n": 0, "max": 0}
    async def fake_partition(backends, model, claims):
        active["n"] += 1
        active["max"] = max(active["max"], active["n"])
        await asyncio.sleep(0)          # yield — a concurrent task would run here if unlocked
        active["n"] -= 1
        return [[c["id"] for c in claims]]
    monkeypatch.setattr(_hyp_mod, "_llm_partition_exclusive_groups", fake_partition)
    pool1 = _PartitionPool({1: _c(2.0, [2], judged=False), 2: _c(1.0, [1], judged=False)})
    pool2 = _PartitionPool({3: _c(2.0, [4], judged=False), 4: _c(1.0, [3], judged=False)})
    await asyncio.gather(
        recompute_exclusivity_posteriors(pool1, temperature=1.0),
        recompute_exclusivity_posteriors(pool2, temperature=1.0),
    )
    assert active["max"] == 1, "recompute serialized — never two partitions in flight"


# ── _llm_partition_exclusive_groups: response validation ──────────────────────


class _PartResp:
    def __init__(self, content): self._content = content
    def raise_for_status(self): pass
    def json(self): return {"choices": [{"message": {"content": self._content}}]}


class _PartClient:
    def __init__(self, content): self._content = content
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def post(self, *a, **k): return _PartResp(self._content)


def _patch_part_http(monkeypatch, content):
    monkeypatch.setattr(_hyp_mod.httpx, "AsyncClient",
                        lambda *a, **k: _PartClient(content))


class TestPartitionValidation:

    @pytest.mark.asyncio
    async def test_valid_partition_maps_indices_to_ids(self, monkeypatch):
        _patch_part_http(monkeypatch, json.dumps({"groups": [[1, 3], [2]]}))
        out = await _hyp_mod._llm_partition_exclusive_groups(
            ["http://b"], "m",
            [{"id": 10, "description": "a"}, {"id": 20, "description": "b"},
             {"id": 30, "description": "c"}])
        assert sorted(sorted(g) for g in out) == [[10, 30], [20]]

    @pytest.mark.asyncio
    async def test_incomplete_partition_is_rejected(self, monkeypatch):
        _patch_part_http(monkeypatch, json.dumps({"groups": [[1]]}))   # 2 omitted
        out = await _hyp_mod._llm_partition_exclusive_groups(
            ["http://b"], "m",
            [{"id": 10, "description": "a"}, {"id": 20, "description": "b"}])
        assert out is None

    @pytest.mark.asyncio
    async def test_malformed_group_shape_is_rejected(self, monkeypatch):
        # {"groups":[1,2]} — ints where groups (lists) are expected. Must return
        # None (not raise), so recompute defers only this component (codex).
        _patch_part_http(monkeypatch, json.dumps({"groups": [1, 2]}))
        out = await _hyp_mod._llm_partition_exclusive_groups(
            ["http://b"], "m",
            [{"id": 10, "description": "a"}, {"id": 20, "description": "b"}])
        assert out is None

    @pytest.mark.asyncio
    async def test_duplicate_index_is_rejected(self, monkeypatch):
        _patch_part_http(monkeypatch, json.dumps({"groups": [[1], [1, 2]]}))
        out = await _hyp_mod._llm_partition_exclusive_groups(
            ["http://b"], "m",
            [{"id": 10, "description": "a"}, {"id": 20, "description": "b"}])
        assert out is None

    @pytest.mark.asyncio
    async def test_single_claim_trivial_partition_no_llm(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("no LLM for a single claim")
        monkeypatch.setattr(_hyp_mod.httpx, "AsyncClient", boom)
        out = await _hyp_mod._llm_partition_exclusive_groups(
            ["http://b"], "m", [{"id": 10, "description": "a"}])
        assert out == [[10]]

    @pytest.mark.asyncio
    async def test_no_backend_returns_none(self):
        out = await _hyp_mod._llm_partition_exclusive_groups(
            [], "m", [{"id": 1, "description": "a"}, {"id": 2, "description": "b"}])
        assert out is None

    @pytest.mark.asyncio
    async def test_oversize_returns_none(self):
        claims = [{"id": i, "description": "a"}
                  for i in range(_hyp_mod._PARTITION_MAX_CLAIMS + 1)]
        out = await _hyp_mod._llm_partition_exclusive_groups(["http://b"], "m", claims)
        assert out is None


# ── select_discriminating_experiment: groups by exclusive_group ───────────────

class _FetchPool:
    def __init__(self, rows=None, raises=False):
        self._rows = rows or []
        self._raises = raises

    async def fetch(self, sql, *args):
        if self._raises:
            raise RuntimeError("query boom")
        return self._rows


@pytest.mark.asyncio
async def test_select_experiment_none_when_no_competition():
    assert await select_discriminating_experiment(_FetchPool([])) is None


@pytest.mark.asyncio
async def test_select_experiment_picks_frontrunner_of_max_entropy_group():
    rows = [
        {"id": 1, "posterior": 0.55, "exclusive_group": 100},   # group 100: near-uniform
        {"id": 2, "posterior": 0.45, "exclusive_group": 100},
        {"id": 3, "posterior": 0.9, "exclusive_group": 200},    # group 200: skewed
        {"id": 4, "posterior": 0.1, "exclusive_group": 200},
    ]
    assert await select_discriminating_experiment(_FetchPool(rows)) == 1


@pytest.mark.asyncio
async def test_select_experiment_skips_singleton_groups():
    rows = [{"id": 5, "posterior": 1.0, "exclusive_group": 500}]   # alone in its group
    assert await select_discriminating_experiment(_FetchPool(rows)) is None


@pytest.mark.asyncio
async def test_select_experiment_groups_by_unique_key_no_topology():
    """DB-wide grouping by the globally-unique key: members sharing a key ARE one
    exclusive group regardless of whether they directly compete (a compatible
    bridge may have resolved), and DISTINCT keys never merge."""
    rows = [
        {"id": 1, "posterior": 0.51, "exclusive_group": 100},   # 1 & 3 share key 100
        {"id": 3, "posterior": 0.49, "exclusive_group": 100},   # (not adjacent — bridge gone)
        {"id": 7, "posterior": 0.9, "exclusive_group": 200},    # distinct group, skewed
        {"id": 8, "posterior": 0.1, "exclusive_group": 200},
    ]
    # the near-uniform {1,3} group wins; {7,8} is not merged into it (distinct key)
    assert await select_discriminating_experiment(_FetchPool(rows)) in (1, 3)


@pytest.mark.asyncio
async def test_select_experiment_fail_open_on_error():
    assert await select_discriminating_experiment(_FetchPool(raises=True)) is None


# ── _do_verification gating: info-gain only for DIFFUSE verifies with A4 on ──

def _verify_bridge(monkeypatch, *, chosen):
    bridge = SymbolBridge(make_mock_graph())
    bridge._graph.pool.fetchval = AsyncMock(return_value=0)     # generic fallback: no low-conf
    monkeypatch.setattr(_hyp_mod, "select_discriminating_experiment",
                        AsyncMock(return_value=chosen))
    bridge._trigger_abductive_for_disputed = AsyncMock()
    bridge._do_dreamstate = AsyncMock()
    return bridge


@pytest.mark.asyncio
async def test_do_verification_infogain_on_diffuse_when_enabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "hypothesis_posterior_enabled", True)
    bridge = _verify_bridge(monkeypatch, chosen=7)
    await bridge._do_verification(None)
    bridge._trigger_abductive_for_disputed.assert_awaited_once_with({'hypothesis_id': 7})
    bridge._do_dreamstate.assert_not_awaited()                  # info-gain path returned early


@pytest.mark.asyncio
async def test_do_verification_skips_infogain_when_flag_off(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "hypothesis_posterior_enabled", False)
    bridge = _verify_bridge(monkeypatch, chosen=7)
    await bridge._do_verification(None)
    bridge._trigger_abductive_for_disputed.assert_not_awaited()  # gated off → generic path


@pytest.mark.asyncio
async def test_do_verification_skips_infogain_for_non_hypothesis_target(monkeypatch):
    """Codex P2: a non-hypothesis target (e.g. a prediction concern) must NOT be
    'handled'/relieved by an unrelated info-gain hypothesis."""
    monkeypatch.setattr(sym_config.settings, "hypothesis_posterior_enabled", True)
    bridge = _verify_bridge(monkeypatch, chosen=7)
    await bridge._do_verification({'kind': 'prediction', 'ref': {'prediction_id': 5}})
    bridge._trigger_abductive_for_disputed.assert_not_awaited()  # target preserved, not hijacked
