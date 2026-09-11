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
    StanceItem, compute_directive, directive_for, mode, read_stance, stance_prose,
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
             "evidence_mass": 4.0, "sum_weighted_valence": 3.0, "label": "dayyan james"}]
    stance = await read_stance(_StancePool(rows), owner_agent="michelle")
    assert len(stance) == 1
    it = stance[0]
    assert it.node_id == 72 and it.label == "dayyan james"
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
