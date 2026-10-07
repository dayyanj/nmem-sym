"""Phase E: reality-test prediction self-beliefs against the outcome ledger + flip contradicted ones.

Covers `_extract_pred_domain` and `reality_test_prediction_beliefs` (the flip-to-positive backstop):
default-OFF is a no-op; a belief contradicted by current resolved accuracy is archived and a calibrated
positive asserted; a domain with no current evidence is left untested (conservative). Mock-pool units;
the honest-denominator half (collect_stats) and the live flips are verified on the Michelle canary.
"""
import pytest

import nmem_sym.self_model as sm
from nmem_sym import config
from nmem_sym.self_model import _extract_pred_domain, reality_test_prediction_beliefs


def test_extract_pred_domain():
    assert _extract_pred_domain("My predictions about concept are often wrong (accuracy: 22%)") == "concept"
    assert _extract_pred_domain("My predictions about property are often wrong") == "property"
    assert _extract_pred_domain("I struggle with property predictions") == "property"
    assert _extract_pred_domain("I have dense knowledge about concept") is None
    assert _extract_pred_domain("") is None


class _Emb:
    def embed(self, text):
        return [0.0, 0.1, 0.2]


class _Pool:
    """Fake: fetch() returns preset belief rows; execute() records archive id-lists + positive upserts."""

    def __init__(self, rows):
        self._rows = rows
        self.archived_ids = []
        self.upserts = []          # list of (label, normalized_label, ...) tuples

    async def fetch(self, sql, *args):
        return self._rows

    async def execute(self, sql, *args):
        if "SET archived = true" in sql:
            ids = args[0]                         # args[0] is the bigint[] id list
            self.archived_ids.extend(ids)
            return f"UPDATE {len(ids)}"           # mirror asyncpg's status string (rowcount)
        elif "INSERT INTO symbol_nodes" in sql:
            self.upserts.append(args)             # (label, normalized_label, embedding, source_ids, salience)
            return "INSERT 0 1"


def _belief(node_id, label, nlab=""):
    return {"id": node_id, "label": label, "normalized_label": nlab}


@pytest.mark.asyncio
async def test_off_by_default_is_noop(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", False)
    pool = _Pool([_belief(1, "My predictions about concept are often wrong")])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {"concept": {"accuracy": 0.88}})
    assert out == {"archived": 0, "flipped": 0}
    assert pool.archived_ids == [] and pool.upserts == []


@pytest.mark.asyncio
async def test_contradicted_belief_archived_and_flipped_reliable(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
    pool = _Pool([
        _belief(827, "My predictions about concept are often wrong (accuracy: 0%)"),
        _belief(1131, "My predictions about concept are often wrong (accuracy: 22%)"),
    ])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {"concept": {"accuracy": 0.883}})
    assert out == {"archived": 2, "flipped": 1}          # both orphans archived, ONE positive asserted
    assert set(pool.archived_ids) == {827, 1131}
    assert len(pool.upserts) == 1
    assert "reliable" in pool.upserts[0][0]              # >=0.7 → "reliable"


@pytest.mark.asyncio
async def test_struggle_limitation_flipped(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
    pool = _Pool([_belief(2420, "I struggle with property predictions")])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {"property": {"accuracy": 0.767}})
    assert out["archived"] == 1 and out["flipped"] == 1
    assert "reliable" in pool.upserts[0][0]


@pytest.mark.asyncio
async def test_neutral_zone_flips_to_calibrated_positive(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
    pool = _Pool([_belief(5, "My predictions about event are often wrong")])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {"event": {"accuracy": 0.5}})
    assert out["archived"] == 1 and out["flipped"] == 1
    assert "mostly sound (50%)" in pool.upserts[0][0]    # 0.3+margin<=acc<0.7 → calibrated, not "reliable"


@pytest.mark.asyncio
async def test_canonical_row_flipped_in_place_not_archived(monkeypatch):
    # The canonical accuracy row shares the positive's structural identity → the upsert flips it in place;
    # it must NOT also be archived (that would archive the just-written positive). Orphans ARE archived.
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
    pos_ident = sm.self_identity('prediction_accuracy', 'property', sm.SCOPE_TYPE)
    pool = _Pool([
        _belief(2408, "My predictions about property are often wrong", pos_ident),   # canonical
        _belief(999, "My predictions about property are often wrong (accuracy: 5%)", "legacy-orphan"),
    ])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {"property": {"accuracy": 0.767}})
    assert out["flipped"] == 1
    assert pool.archived_ids == [999]                   # orphan archived; canonical 2408 flipped in place


@pytest.mark.asyncio
async def test_hysteresis_band_not_flipped(monkeypatch):
    # Just above limitation_threshold but within the hysteresis margin → NOT flipped (avoids boundary churn).
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    pool = _Pool([_belief(9, "My predictions about concept are often wrong")])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {"concept": {"accuracy": 0.35}})
    assert out == {"archived": 0, "flipped": 0}          # 0.3 < 0.35 < 0.4 (lim+margin) → held


@pytest.mark.asyncio
async def test_no_current_evidence_leaves_belief_untested(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    pool = _Pool([_belief(9, "My predictions about concept are often wrong")])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {})   # concept absent → unknown
    assert out == {"archived": 0, "flipped": 0}
    assert pool.archived_ids == []


@pytest.mark.asyncio
async def test_still_wrong_belief_is_kept(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    pool = _Pool([_belief(9, "My predictions about risk are often wrong")])
    out = await reality_test_prediction_beliefs(pool, _Emb(), {"risk": {"accuracy": 0.1}})  # still <0.3
    assert out == {"archived": 0, "flipped": 0}          # genuinely-still-wrong belief NOT erased


# ── asymmetric mortality (b): sustained-evidence gate on the strong "reliable" assertion ──────────

@pytest.mark.asyncio
async def test_asym_off_asserts_reliable_regardless_of_sample(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_asymmetric_mortality", False)   # off → current behavior
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
    pool = _Pool([_belief(1, "My predictions about concept are often wrong")])
    await reality_test_prediction_beliefs(pool, _Emb(), {"concept": {"accuracy": 0.9, "confirmed": 5, "refuted": 0}})
    assert "reliable" in pool.upserts[0][0]              # thin evidence but asym off → still "reliable"


@pytest.mark.asyncio
async def test_asym_on_thin_evidence_hedges_to_mostly_sound(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_asymmetric_mortality", True)
    monkeypatch.setattr(config.settings, "self_model_positive_sustained_evidence", 15)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
    pool = _Pool([_belief(1, "My predictions about concept are often wrong")])
    # acc 0.9 would be "reliable", but only 5 resolved (< 15 floor) → hedged (lucky-streak guard)
    await reality_test_prediction_beliefs(pool, _Emb(), {"concept": {"accuracy": 0.9, "confirmed": 5, "refuted": 0}})
    assert "mostly sound (90%)" in pool.upserts[0][0]
    assert "reliable" not in pool.upserts[0][0]


@pytest.mark.asyncio
async def test_asym_on_sustained_evidence_asserts_reliable(monkeypatch):
    monkeypatch.setattr(config.settings, "self_model_reality_test_enabled", True)
    monkeypatch.setattr(config.settings, "self_model_asymmetric_mortality", True)
    monkeypatch.setattr(config.settings, "self_model_positive_sustained_evidence", 15)
    monkeypatch.setattr(config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(config.settings, "self_model_capability_threshold", 0.7)
    pool = _Pool([_belief(1, "My predictions about concept are often wrong")])
    # acc 0.9 with 20 resolved (>= 15) → sustained → strong "reliable"
    await reality_test_prediction_beliefs(pool, _Emb(), {"concept": {"accuracy": 0.9, "confirmed": 18, "refuted": 2}})
    assert "reliable" in pool.upserts[0][0]
