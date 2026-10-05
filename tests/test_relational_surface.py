"""Relational surface layer (Step 3) — stance read + RelationalDirective (canary).

Pure-directive tests (the valence-weighted, bounded, circularity-guarded boost) +
a stance read over a fake pool + mode gating. No behaviour change is exercised —
the canary applies nothing; these check the *shape* it would log.
"""
import pytest

from nmem_sym import config as cfg
from nmem_sym import relational_consolidator as rc
from nmem_sym import relational_surface as rs
from nmem_sym.relational_surface import (
    AttendCandidate, StanceItem, compute_directive, directive_for, mode,
    read_situated_stance, read_stance, relational_self_prose, select_attended,
    situated_directive_for, stance_prose,
)


def _item(ref="symbol_node:10", nid=10, label="spwig", strength=0.8, valence=0.6, relation="self_engages"):
    return StanceItem(counterpart_ref=ref, node_id=nid, label=label, relation=relation,
                      strength=strength, valence=valence)


# ── mode gating ───────────────────────────────────────────────────────────

def test_mode_off_unless_enabled(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", False)
    assert mode() == "off"


def test_mode_reads_setting(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", True)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "canary")
    assert mode() == "canary"
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "active")
    assert mode() == "active"
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "nonsense")
    assert mode() == "canary"   # unknown → safe default


# ── the pure directive (circularity guard) ────────────────────────────────

def test_boost_is_valence_weighted_and_bounded(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surface_max_boost", 0.5)
    d = compute_directive([_item(nid=10, strength=1.0, valence=1.0),   # strong + warm → max
                           _item(nid=11, strength=1.0, valence=0.5),   # strong, half-warm
                           _item(nid=12, strength=0.5, valence=1.0)])  # half-strong, warm
    assert d.attention_boost[10] == 0.5            # capped at max_boost
    assert d.attention_boost[11] == 0.25           # 1.0*0.5*0.5
    assert d.attention_boost[12] == 0.25           # 0.5*1.0*0.5
    assert d.input_state == "ok"


def test_fraught_relationship_gets_no_boost():
    # A negative-valence (fraught) relationship must NOT pull attention (§14.4).
    d = compute_directive([_item(nid=10, strength=0.9, valence=-0.8),
                           _item(nid=11, strength=0.9, valence=0.0)])
    assert 10 not in d.attention_boost            # fraught → no boost
    assert 11 not in d.attention_boost            # neutral (valence 0) → no boost
    assert d.attention_boost == {}


def test_empty_stance_is_neutral_missing():
    d = compute_directive([])
    assert d.attention_boost == {} and d.input_state == "missing"


def test_nonfinite_inputs_fail_closed():
    # NaN/inf strength or valence, or a bad cap, must produce NO boost (codex surface #3).
    assert compute_directive([_item(nid=10, strength=float("nan"), valence=1.0)]).attention_boost == {}
    assert compute_directive([_item(nid=10, strength=1.0, valence=float("nan"))]).attention_boost == {}
    assert compute_directive([_item(nid=10, strength=1.0, valence=1.0)],
                             max_boost=float("inf")).attention_boost == {}
    assert compute_directive([_item(nid=10, strength=1.0, valence=1.0)],
                             max_boost=-0.5).attention_boost == {}


def test_boost_never_exceeds_cap_after_rounding():
    d = compute_directive([_item(nid=10, strength=1.0, valence=1.0)], max_boost=0.12346)
    assert d.attention_boost[10] <= 0.12346          # clamp AFTER rounding


def test_duplicate_node_id_takes_max_boost():
    d = compute_directive([_item(nid=10, strength=0.4, valence=0.4),    # smaller
                           _item(nid=10, strength=1.0, valence=1.0)],   # larger
                          max_boost=0.5)
    assert d.attention_boost[10] == 0.5              # strongest wins, order-independent


def test_directive_skips_unlinked_counterparts():
    d = compute_directive([_item(nid=None, strength=1.0, valence=1.0)])
    assert d.attention_boost == {}                 # no node id → nothing to boost


def test_provenance_has_top_and_count():
    d = compute_directive([_item(nid=10, label="spwig", strength=0.8, valence=0.6)])
    assert d.provenance["n_grounded"] == 1
    assert d.provenance["top"][0][0] == "spwig"


# ── stance prose (narrative path, slice 2 — shares the stance) ─────────────

def test_stance_prose():
    assert stance_prose([]) is None
    p = stance_prose([_item(label="spwig"), _item(label="the founder")])
    assert p == "You are oriented around spwig, the founder."


# ── stance read over a fake pool ──────────────────────────────────────────

class _StancePool:
    def __init__(self, rows): self._rows = rows
    async def execute(self, *a): return None            # _ensure_table DDL
    async def fetch(self, sql, *a):
        assert "FROM symbol_relational_edges" in sql and "status = 'grounded'" in sql
        return self._rows[:a[1]]


@pytest.fixture
def _surf_on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", True)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "canary")
    monkeypatch.setattr(rc, "_table_ready", True)   # skip DDL on the fake


@pytest.mark.asyncio
async def test_read_stance_maps_rows(_surf_on):
    rows = [{"counterpart_ref": "symbol_node:72", "counterpart_node_id": 72,
             "counterpart_type": "entity", "relation": "self_engages",
             "evidence_mass": 4.0, "sum_weighted_valence": 3.0, "label": "operator james",
             "meta_name": None}]
    stance = await read_stance(_StancePool(rows), owner_agent="agent_m")
    assert len(stance) == 1
    it = stance[0]
    assert it.node_id == 72 and it.label == "operator james"
    assert it.strength == 1.0                       # min(1, 4.0/2.0)
    assert it.valence == pytest.approx(0.75)        # 3.0/4.0


@pytest.mark.asyncio
async def test_read_stance_empty_when_off(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", False)
    assert await read_stance(_StancePool([]), owner_agent="m") == []


@pytest.mark.asyncio
async def test_directive_for_disabled(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", False)
    d = await directive_for(_StancePool([]), owner_agent="m")
    assert d.input_state == "disabled" and d.attention_boost == {}


@pytest.mark.asyncio
async def test_directive_for_distinguishes_error_from_missing(_surf_on):
    # empty read → 'missing'; a read ERROR → 'error' (codex surface #5).
    d_missing = await directive_for(_StancePool([]), owner_agent="m")
    assert d_missing.input_state == "missing"

    class _BoomPool:
        async def execute(self, *a): return None
        async def fetch(self, *a): raise RuntimeError("db down")
    d_err = await directive_for(_BoomPool(), owner_agent="m")
    assert d_err.input_state == "error" and d_err.attention_boost == {}


# ── situated (context-conditioned) read — design §14.8 ────────────────────

class _SituatedPool:
    """Fake pool that returns rows only whose node_id is in the queried active set —
    i.e. it honours the counterpart_node_id = ANY($2) filter the situated query adds."""
    def __init__(self, rows): self._rows = rows
    async def execute(self, *a): return None
    async def fetch(self, sql, *a):
        assert "counterpart_node_id = ANY" in sql   # the situatedness filter is present
        owner, active_ids, lim = a[0], set(a[1]), a[2]
        hit = [r for r in self._rows if r["counterpart_node_id"] in active_ids]
        return hit[:lim]


_SIT_ROWS = [
    {"counterpart_ref": "symbol_node:72", "counterpart_node_id": 72,
     "counterpart_type": "entity", "relation": "self_engages",
     "evidence_mass": 6.0, "sum_weighted_valence": 4.5, "label": "operator james",
     "meta_name": None},
    {"counterpart_ref": "symbol_node:99", "counterpart_node_id": 99,
     "counterpart_type": "concept", "relation": "self_relies_on",
     "evidence_mass": 4.0, "sum_weighted_valence": 3.0, "label": "spwig",
     "meta_name": None},
]


@pytest.mark.asyncio
async def test_situated_stance_projects_onto_active_nodes(_surf_on):
    # Only relationships whose counterpart is present in the situation come back.
    stance = await read_situated_stance(_SituatedPool(_SIT_ROWS), owner_agent="agent_m",
                                        active_node_ids=[72, 1000])
    assert [it.node_id for it in stance] == [72]   # 99 not present → excluded


@pytest.mark.asyncio
async def test_situated_stance_empty_situation_is_noop(_surf_on):
    # No activation → no situation → [] WITHOUT a query (a turn with nothing live).
    class _NoQuery(_SituatedPool):
        async def fetch(self, *a): raise AssertionError("must not query on empty situation")
    assert await read_situated_stance(_NoQuery(_SIT_ROWS), owner_agent="m", active_node_ids=[]) == []


@pytest.mark.asyncio
async def test_situated_directive_carries_situation_size(_surf_on):
    d = await situated_directive_for(_SituatedPool(_SIT_ROWS), owner_agent="agent_m",
                                     active_node_ids=[72, 99, 1000])
    assert d.input_state == "ok"
    assert set(d.attention_boost) == {72, 99}          # both live this situation
    assert d.provenance["n_situation"] == 3            # size of the situation, for eval


@pytest.mark.asyncio
async def test_situated_directive_empty_situation_missing(_surf_on):
    d = await situated_directive_for(_SituatedPool(_SIT_ROWS), owner_agent="m", active_node_ids=[])
    assert d.input_state == "missing" and d.attention_boost == {}


@pytest.mark.asyncio
async def test_situated_directive_distinguishes_error(_surf_on):
    class _BoomPool:
        async def execute(self, *a): return None
        async def fetch(self, *a): raise RuntimeError("db down")
    d = await situated_directive_for(_BoomPool(), owner_agent="m", active_node_ids=[72])
    assert d.input_state == "error" and d.attention_boost == {}


@pytest.mark.asyncio
async def test_situated_stance_disabled_when_off(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", False)
    assert await read_situated_stance(_SituatedPool(_SIT_ROWS), owner_agent="m",
                                      active_node_ids=[72]) == []
    d = await situated_directive_for(_SituatedPool(_SIT_ROWS), owner_agent="m", active_node_ids=[72])
    assert d.input_state == "disabled"


# ── active actuator: novelty-quota attention selection (design §14.4) ──────────

def _c(nid, base, novel=False):
    return AttendCandidate(node_id=nid, base=base, novel=novel)


def test_select_attended_empty_or_zero_k():
    assert select_attended([], {1: 0.5}, k=3, novelty_quota=1) == set()
    assert select_attended([_c(1, 0.9)], {}, k=0, novelty_quota=1) == set()


def test_quota_protects_competitive_novel_from_boost_eviction():
    # A(0.9 nonnovel), B(0.5 novel, in baseline top-2), C(0.2 relationship, +0.5→0.7).
    cands = [_c(1, 0.9), _c(2, 0.5, novel=True), _c(3, 0.2)]
    # quota=0 (ablation): boost re-rank evicts the novel node B.
    assert select_attended(cands, {3: 0.5}, k=2, novelty_quota=0) == {1, 3}
    # quota=1: B is reserved, so the boost cannot evict it.
    assert select_attended(cands, {3: 0.5}, k=2, novelty_quota=1) == {1, 2}


def test_boost_still_promotes_relationship_when_slots_remain():
    # A(0.9), B(0.5 novel), C(0.2 rel +0.5→0.7), D(0.4). k=3, quota=1.
    cands = [_c(1, 0.9), _c(2, 0.5, novel=True), _c(3, 0.2), _c(4, 0.4)]
    sel = select_attended(cands, {3: 0.5}, k=3, novelty_quota=1)
    assert sel == {1, 2, 3}          # B protected, C promoted by boost, D dropped


def test_quota_capped_by_available_novel_and_k():
    # Only one novel node though quota=3 → reserve just the one; rest by base+boost.
    cands = [_c(1, 0.9), _c(2, 0.8), _c(3, 0.1, novel=True)]
    sel = select_attended(cands, {}, k=2, novelty_quota=3)
    # baseline top-2 = {1,2}; node 3 (novel) NOT in baseline top-2 → not competitive →
    # not reserved; selection stays {1,2}.
    assert sel == {1, 2}


def test_reserved_only_counts_novel_in_baseline_topk():
    # A novel but very low base (not competitive) must not waste a reserved slot.
    cands = [_c(1, 0.9), _c(2, 0.7), _c(3, 0.05, novel=True)]
    sel = select_attended(cands, {3: 0.5}, k=2, novelty_quota=2)
    # 3's base+boost=0.55 < 0.7,0.9 and it's not in baseline top-2 → excluded.
    assert sel == {1, 2}


# ── narrative path (slice 2): situated relational_self_prose ───────────────────

@pytest.mark.asyncio
async def test_relational_self_prose_situated_with_fallback(_surf_on, monkeypatch):
    calls = {}
    async def fake_situated(pool, *, owner_agent, active_node_ids, limit=None):
        return [_item(label="spwig")] if active_node_ids == [72] else []
    async def fake_global(pool, *, owner_agent, limit=None):
        calls["global"] = True
        return [_item(label="the founder")]
    monkeypatch.setattr(rs, "read_situated_stance", fake_situated)
    monkeypatch.setattr(rs, "read_stance", fake_global)

    # situation has a live relationship → situated prose
    assert await relational_self_prose(object(), owner_agent="m", context_node_ids=[72]) \
        == "You are oriented around spwig."
    # situation present but nothing live → fall back to the durable core
    assert await relational_self_prose(object(), owner_agent="m", context_node_ids=[999]) \
        == "You are oriented around the founder."
    assert calls.get("global")
    # no situation → global stance
    assert await relational_self_prose(object(), owner_agent="m") \
        == "You are oriented around the founder."


@pytest.mark.asyncio
async def test_relational_self_prose_off_is_none(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", False)
    assert await relational_self_prose(object(), owner_agent="m", context_node_ids=[1]) is None


# ── self_role rollup (design §6) — "my place in the world" ────────────────────

from nmem_sym.relational_surface import relational_self_narrative  # noqa: E402


class _RollupPool:
    """Returns grounded edges (already ordered by mass desc) across relations."""
    def __init__(self, rows): self._rows = rows
    async def execute(self, *a): return None
    async def fetch(self, sql, *a):
        assert "status = 'grounded'" in sql and "symbol_relational_edges" in sql
        return self._rows


def _edge(rel, ref, label, mass, meta_name=None):
    return {"relation": rel, "counterpart_ref": ref, "evidence_mass": mass,
            "label": label, "meta_name": meta_name}


@pytest.mark.asyncio
async def test_self_role_rollup_composes_all_relations(_surf_on):
    rows = [
        _edge("self_engages", "symbol_node:1", "spwig", 6.0),
        _edge("self_engages", "symbol_node:2", "operator james", 5.0),
        _edge("self_conflicts_with", "symbol_node:3", "pricing", 3.0),
        # id-keyed relations read the carried display name (name-carry), NOT the raw id
        _edge("self_defers_to", "authority:7", None, 4.0, meta_name="the founder"),
        _edge("self_collaborates_with", "peer:agent_a", None, 4.5, meta_name="AGENT_A"),
    ]
    text = await relational_self_narrative(_RollupPool(rows), owner_agent="agent_m")
    # reading order: engages, collaborates, defers, (relates), conflicts
    assert text == ("You are oriented around spwig, operator james; "
                    "collaborating with AGENT_A; deferring to the founder; "
                    "in unresolved tension with pricing.")


@pytest.mark.asyncio
async def test_self_role_rollup_strips_id_when_no_name(_surf_on):
    # without a carried name, an id-keyed counterpart falls back to the stripped id
    rows = [_edge("self_defers_to", "authority:7", None, 4.0)]
    text = await relational_self_narrative(_RollupPool(rows), owner_agent="m")
    assert text == "You are deferring to 7."


@pytest.mark.asyncio
async def test_self_role_rollup_caps_per_relation(_surf_on):
    rows = [_edge("self_engages", f"symbol_node:{i}", f"e{i}", 9.0 - i) for i in range(5)]
    text = await relational_self_narrative(_RollupPool(rows), owner_agent="m", per_relation=2)
    assert text == "You are oriented around e0, e1."          # only the top 2 by mass


@pytest.mark.asyncio
async def test_self_role_rollup_empty_is_none(_surf_on):
    assert await relational_self_narrative(_RollupPool([]), owner_agent="m") is None


@pytest.mark.asyncio
async def test_self_role_rollup_off_is_none(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", False)
    assert await relational_self_narrative(_RollupPool([]), owner_agent="m") is None


# ── per-counterpart deference read (Phase 6-B) ─────────────────────────────

class _DeferPool:
    """Fake pool for deference_for: honours the self_defers_to + grounded + ANY(refs) query,
    returning the (single, strongest) row whose ref is in the queried candidate set."""
    def __init__(self, rows): self._rows = rows
    async def execute(self, *a): return None
    async def fetch(self, sql, *a):
        assert "self_defers_to" not in sql          # relation is a bound param, not inlined
        assert "re.relation = $2" in sql and "status = 'grounded'" in sql
        assert "counterpart_ref = ANY" in sql
        owner, relation, refs = a[0], a[1], set(a[2])
        assert relation == "self_defers_to"
        hit = [r for r in self._rows if r["counterpart_ref"] in refs]
        hit.sort(key=lambda r: -r["evidence_mass"])
        return hit[:1]


@pytest.fixture
def _table_ready(monkeypatch):
    monkeypatch.setattr(rc, "_table_ready", True)   # skip DDL on the fake


@pytest.mark.asyncio
async def test_deference_grounded_warm(_table_ready):
    # A grounded, warm self_defers_to edge → strength/valence derived, grounded True.
    rows = [{"counterpart_ref": "authority:operator", "evidence_mass": 4.0,
             "sum_weighted_valence": 3.0}]
    d = await rs.deference_for(_DeferPool(rows), owner_agent="agent_m",
                               counterpart_refs=["authority:operator"])
    assert d.grounded is True
    assert d.strength == 1.0                          # min(1, 4.0/k_mass) — k_mass<=4 here
    assert d.valence == pytest.approx(0.75)           # 3.0/4.0
    assert d.counterpart_ref == "authority:operator"


@pytest.mark.asyncio
async def test_deference_absent_is_stranger(_table_ready):
    d = await rs.deference_for(_DeferPool([]), owner_agent="m",
                               counterpart_refs=["authority:nobody"])
    assert d is rs._NO_DEFERENCE
    assert d.grounded is False and d.strength == 0.0


@pytest.mark.asyncio
async def test_deference_no_refs_short_circuits(_table_ready):
    class _NoQuery(_DeferPool):
        async def fetch(self, *a): raise AssertionError("must not query with no refs")
    d = await rs.deference_for(_NoQuery([]), owner_agent="m", counterpart_refs=[])
    assert d is rs._NO_DEFERENCE


@pytest.mark.asyncio
async def test_deference_read_error_is_stranger(_table_ready):
    class _BoomPool:
        async def execute(self, *a): return None
        async def fetch(self, *a): raise RuntimeError("db down")
    d = await rs.deference_for(_BoomPool(), owner_agent="m",
                               counterpart_refs=["authority:x"])
    assert d is rs._NO_DEFERENCE                       # fail-open, never raises


@pytest.mark.asyncio
async def test_deference_picks_strongest_among_refs(_table_ready):
    # A person addressable under two refs → the strongest grounded edge wins (Phase 6-A alias
    # union relies on this: the read is handed multiple candidate refs).
    rows = [{"counterpart_ref": "authority:dj", "evidence_mass": 2.0, "sum_weighted_valence": 1.0},
            {"counterpart_ref": "person:7", "evidence_mass": 6.0, "sum_weighted_valence": 5.0}]
    d = await rs.deference_for(_DeferPool(rows), owner_agent="m",
                               counterpart_refs=["authority:dj", "person:7"])
    assert d.counterpart_ref == "person:7"            # higher evidence_mass


@pytest.mark.asyncio
async def test_deference_nonfinite_evidence_is_stranger(_table_ready):
    # A stored edge with NaN/Inf evidence must NOT pass through as max warm deference:
    # strength_of/valence_of clamp their inputs, so the raw fields are validated first (codex P2).
    for bad in (float("nan"), float("inf"), float("-inf")):
        rows = [{"counterpart_ref": "authority:x", "evidence_mass": 4.0, "sum_weighted_valence": bad}]
        d = await rs.deference_for(_DeferPool(rows), owner_agent="m",
                                   counterpart_refs=["authority:x"])
        assert d is rs._NO_DEFERENCE, bad
        rows2 = [{"counterpart_ref": "authority:x", "evidence_mass": bad, "sum_weighted_valence": 1.0}]
        d2 = await rs.deference_for(_DeferPool(rows2), owner_agent="m",
                                    counterpart_refs=["authority:x"])
        assert d2 is rs._NO_DEFERENCE, bad


# ── deference_with_aliases: the Phase 6-A convergence read (record → lookup) ──

class _ConvergePool:
    """One fake pool serving BOTH the alias table (insert/select) and the deference-edge select,
    so a record→lookup integration test exercises the real union in deference_with_aliases."""
    def __init__(self, edges): self.edges = edges; self.aliases = []
    async def execute(self, sql, *a):
        if "INSERT INTO symbol_person_aliases" in sql:
            owner, ra, rb, _src = a
            self.aliases.append({"owner": owner, "ref_a": ra, "ref_b": rb})
        # CREATE/INDEX DDL → no-op

    async def fetch(self, sql, *a):
        if "FROM symbol_person_aliases" in sql:
            owner, ref = a[0], a[1]
            return [{"ref_a": r["ref_a"], "ref_b": r["ref_b"]} for r in self.aliases
                    if r["owner"] == owner and (r["ref_a"] == ref or r["ref_b"] == ref)]
        owner, relation, refs = a[0], a[1], set(a[2])       # deference edge query
        assert relation == "self_defers_to"
        hit = [e for e in self.edges if e["counterpart_ref"] in refs]
        hit.sort(key=lambda e: -e["evidence_mass"])
        return hit[:1]


@pytest.mark.asyncio
async def test_deference_with_aliases_converges(monkeypatch):
    from nmem_sym import person_alias as pa
    monkeypatch.setattr(rc, "_table_ready", True)
    monkeypatch.setattr(pa, "_table_ready", True)
    pool = _ConvergePool([{"counterpart_ref": "authority:Operator",
                           "evidence_mass": 4.0, "sum_weighted_valence": 3.0}])
    # deference lives under the declared name; the person is addressed by a voice-resolved id.
    d0 = await rs.deference_with_aliases(pool, owner_agent="m", ref="person:7")
    assert d0 is rs._NO_DEFERENCE                           # no alias yet → not found
    await pa.record_alias(pool, owner_agent="m", ref_a="person:7", ref_b="Operator")
    d1 = await rs.deference_with_aliases(pool, owner_agent="m", ref="person:7")
    assert d1.grounded and d1.counterpart_ref == "authority:Operator"   # union converged
    assert d1.strength == 1.0 and d1.valence == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_deference_with_aliases_direct_hit_no_alias(monkeypatch):
    from nmem_sym import person_alias as pa
    monkeypatch.setattr(rc, "_table_ready", True)
    monkeypatch.setattr(pa, "_table_ready", True)
    pool = _ConvergePool([{"counterpart_ref": "authority:operator",
                           "evidence_mass": 4.0, "sum_weighted_valence": 3.0}])
    d = await rs.deference_with_aliases(pool, owner_agent="m", ref="operator")
    assert d.grounded and d.counterpart_ref == "authority:operator"     # literal ref, no alias needed


@pytest.mark.asyncio
async def test_deference_with_aliases_empty_ref(monkeypatch):
    monkeypatch.setattr(rc, "_table_ready", True)
    assert await rs.deference_with_aliases(_ConvergePool([]), owner_agent="m", ref="") \
        is rs._NO_DEFERENCE
