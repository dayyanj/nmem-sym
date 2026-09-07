"""Typed world-model P(S′|S,A) (Slice D+, Gap 4a) — symbol_transitions + inference.

Pure inference tests + mock-pool record/predict. Opt-in; default off is a no-op.
"""
import pytest

from nmem_sym import config as wcfg
from nmem_sym import world_model
from nmem_sym.world_model import _infer, predict_next_state, record_transition


class _Pool:
    def __init__(self, rows=None, raise_on=None):
        self._rows = rows or []
        self._raise_on = raise_on
        self.execs = []

    async def execute(self, sql, *args):
        if self._raise_on == "execute":
            raise RuntimeError("execute boom")
        self.execs.append((sql, args))

    async def fetch(self, sql, *args):
        if self._raise_on == "fetch":
            raise RuntimeError("fetch boom")
        return self._rows


@pytest.fixture(autouse=True)
def _reset_table(monkeypatch):
    monkeypatch.setattr(world_model, "_table_ready", False)


# ── _infer (pure) ────────────────────────────────────────────────

def test_infer_smoothed_distribution_sums_to_one():
    p = _infer({"success": 6, "failure": 4}, smoothing=0.5)
    assert sum(p.values()) == pytest.approx(1.0)
    assert p["success"] > p["failure"]                   # ranks by observed count


def test_infer_single_observation_is_not_certain():
    """Codex P2: smoothing spans the full status support, so ONE observed status doesn't
    become a 100% prediction and unobserved statuses stay non-zero."""
    p = _infer({"success": 1})
    assert p["success"] < 1.0                             # not certain from one sample
    assert p["failure"] > 0.0 and p["error"] > 0.0       # unobserved statuses non-zero
    assert sum(p.values()) == pytest.approx(1.0)


def test_infer_empty_is_empty():
    assert _infer({}) == {}                               # no data → no fabricated distribution


# ── record_transition ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_record_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", False)
    pool = _Pool()
    assert await record_transition(pool, state="deep_cycle", action="code_fix",
                                   next_state="success") is False
    assert pool.execs == []


@pytest.mark.asyncio
async def test_record_missing_fields_is_noop(monkeypatch):
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", True)
    assert await record_transition(_Pool(), state="", action="a", next_state="s") is False


@pytest.mark.asyncio
async def test_record_upserts_transition(monkeypatch):
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", True)
    pool = _Pool()
    ok = await record_transition(pool, state="drive:coherence", action="code_fix",
                                 next_state="success")
    assert ok is True
    up = next(c for c in pool.execs if "INSERT INTO symbol_transitions" in c[0])
    assert up[1] == ("", "drive:coherence", "code_fix", "success")


@pytest.mark.asyncio
async def test_record_fail_open(monkeypatch):
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", True)
    assert await record_transition(_Pool(raise_on="execute"), state="s", action="a",
                                   next_state="x") is False


# ── predict_next_state ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_predict_disabled_and_unseen(monkeypatch):
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", False)
    assert await predict_next_state(_Pool(rows=[{"next_state": "success", "count": 3}]),
                                    "s", "a") is None
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", True)
    assert await predict_next_state(_Pool(rows=[]), "s", "a") is None   # never observed


@pytest.mark.asyncio
async def test_predict_returns_distribution(monkeypatch):
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", True)
    rows = [{"next_state": "success", "count": 6}, {"next_state": "failure", "count": 4}]
    m = await predict_next_state(_Pool(rows=rows), "drive:coherence", "code_fix")
    assert m is not None and m.total == 10
    assert m.counts == {"success": 6, "failure": 4}
    assert m.most_likely == "success"
    assert sum(m.probabilities.values()) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_predict_fail_open(monkeypatch):
    monkeypatch.setattr(wcfg.settings, "world_model_enabled", True)
    assert await predict_next_state(_Pool(raise_on="fetch"), "s", "a") is None
