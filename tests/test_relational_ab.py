"""LIVE A/B eval of the relational active actuator (design §14.4 outcome proof).

Covers the two new pure-ish pieces: per-firing arm assignment
(SymbolBridge._relational_ab_arm) and the outcome analysis
(relational_eval.ab_outcome_report + _bootstrap_diff_ci). No real DB — the report is
exercised over a fake pool that returns arm↔outcome rows.
"""
import pytest

from nmem_sym import config as cfg
from nmem_sym.bridge import SymbolBridge
from nmem_sym.relational_eval import ab_outcome_report, _bootstrap_diff_ci


# ── arm assignment ──────────────────────────────────────────────────────────

def test_arm_none_when_eval_disabled(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_ab_eval_enabled", False, raising=False)
    assert SymbolBridge._relational_ab_arm("turn-123") is None


def test_arm_none_without_turn_id(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_ab_eval_enabled", True, raising=False)
    assert SymbolBridge._relational_ab_arm(None) is None
    assert SymbolBridge._relational_ab_arm("") is None


def test_arm_is_deterministic_and_valued(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_ab_eval_enabled", True, raising=False)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", True, raising=False)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "active", raising=False)
    a1 = SymbolBridge._relational_ab_arm("turn-abc")
    a2 = SymbolBridge._relational_ab_arm("turn-abc")
    assert a1 == a2 and a1 in ("active", "off")        # same turn → same arm, always valid


def test_arm_is_balanced(monkeypatch):
    monkeypatch.setattr(cfg.settings, "relational_ab_eval_enabled", True, raising=False)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", True, raising=False)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "active", raising=False)
    arms = [SymbolBridge._relational_ab_arm(f"turn-{i}") for i in range(1000)]
    n_active = arms.count("active")
    assert 400 < n_active < 600                         # ~50/50 over 1000 hashed ids


def test_arm_none_when_global_mode_not_active(monkeypatch):
    # The A/B only runs where the actuator is in production ('active') — else the 'active' arm
    # would measure truncation-without-boost (situated_directive_for is mode-gated). (codex)
    monkeypatch.setattr(cfg.settings, "relational_ab_eval_enabled", True, raising=False)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "canary", raising=False)
    assert SymbolBridge._relational_ab_arm("turn-abc") is None
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", False, raising=False)
    assert SymbolBridge._relational_ab_arm("turn-abc") is None


# ── bootstrap CI ────────────────────────────────────────────────────────────

def test_bootstrap_separates_clear_difference():
    active = [1.0] * 50
    off = [0.0] * 50
    ma, mo, diff, lo, hi = _bootstrap_diff_ci(active, off, n_boot=500, seed=1)
    assert ma == 1.0 and mo == 0.0 and diff == 1.0
    assert lo == hi == 1.0                              # no variance → CI collapses to the diff


def test_bootstrap_overlapping_spans_zero():
    active = [0.1, -0.1] * 30
    off = [0.1, -0.1] * 30
    _, _, diff, lo, hi = _bootstrap_diff_ci(active, off, n_boot=500, seed=1)
    assert abs(diff) < 1e-9 and lo < 0 < hi            # identical distributions → CI straddles 0


# ── the report over a fake pool ─────────────────────────────────────────────

class _FakePool:
    def __init__(self, rows): self._rows = rows
    async def fetch(self, sql, *a): return self._rows


def _rows(active_vals, off_vals):
    return ([{"arm": "active", "turn_outcome": v} for v in active_vals]
            + [{"arm": "off", "turn_outcome": v} for v in off_vals])


@pytest.mark.asyncio
async def test_report_insufficient_data():
    pool = _FakePool(_rows([1.0] * 5, [0.0] * 5))       # < min_per_arm
    r = await ab_outcome_report(pool, owner_agent="michelle", min_per_arm=20)
    assert r["verdict"] == "insufficient_data" and r["n_active"] == 5 and r["n_off"] == 5


@pytest.mark.asyncio
async def test_report_active_better():
    pool = _FakePool(_rows([0.8] * 40, [0.2] * 40))
    r = await ab_outcome_report(pool, owner_agent="michelle", min_per_arm=20, n_boot=500)
    assert r["verdict"] == "active_better" and r["ci95_low"] > 0
    assert r["mean_active"] == pytest.approx(0.8) and r["mean_off"] == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_report_off_better():
    pool = _FakePool(_rows([0.1] * 40, [0.9] * 40))
    r = await ab_outcome_report(pool, owner_agent="michelle", min_per_arm=20, n_boot=500)
    assert r["verdict"] == "off_better" and r["ci95_high"] < 0


@pytest.mark.asyncio
async def test_report_inconclusive_when_noisy_overlap():
    # Same noisy distribution in both arms → CI straddles 0 → inconclusive (not a false win).
    vals = [0.6, -0.4, 0.5, -0.5, 0.3, -0.3, 0.4, -0.2] * 5
    pool = _FakePool(_rows(vals, vals))
    r = await ab_outcome_report(pool, owner_agent="michelle", min_per_arm=20, n_boot=500)
    assert r["verdict"] == "inconclusive" and r["ci95_low"] < 0 < r["ci95_high"]
