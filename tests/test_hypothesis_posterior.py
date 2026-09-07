"""
A4 — joint posterior over competing hypotheses.

Competing hypotheses previously held independent evidence scores. A4 maintains a
shared, normalised `posterior` (softmax of evidence_score) over each hypothesis's
competing set, re-normalised whenever any member gets evidence — the A=.54/B=.31/
C=.15 distribution that experiment-selection-by-discrimination (Slice C) needs.
Gated by NMEM_SYM_HYPOTHESIS_POSTERIOR (off → posterior stays NULL, no extra queries).
"""
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym import hypothesis as _hyp_mod
from nmem_sym.bridge import SymbolBridge
from nmem_sym.hypothesis import (
    _softmax,
    renormalize_competitor_posteriors,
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


# ── renormalize_competitor_posteriors: DB flow (mock pool) ───────

class _Pool:
    def __init__(self, *, competes_with, scores_rows=None):
        self._cw = competes_with
        self._scores = scores_rows or []
        self.updates = []       # (id, posterior) from SET posterior = $2 WHERE id = $1
        self.null_ids = []      # ids where posterior set to NULL

    async def fetchrow(self, sql, *args):
        return {"competes_with": self._cw}

    async def fetch(self, sql, *args):
        return self._scores

    async def execute(self, sql, *args):
        if "posterior = NULL" in sql:
            target = args[0]                 # scalar id or a list of ids
            self.null_ids.extend(target if isinstance(target, list) else [target])
        else:
            self.updates.append((args[0], args[1]))


@pytest.mark.asyncio
async def test_renormalize_writes_softmax_over_competitor_set():
    pool = _Pool(
        competes_with=[2, 3],
        scores_rows=[{"id": 1, "status": "speculative", "evidence_score": 2.0},
                     {"id": 2, "status": "speculative", "evidence_score": 1.0},
                     {"id": 3, "status": "speculative", "evidence_score": 0.0}],
    )
    await renormalize_competitor_posteriors(pool, 1, temperature=1.0)
    posts = dict(pool.updates)
    assert set(posts) == {1, 2, 3}
    assert sum(posts.values()) == pytest.approx(1.0)
    assert posts[1] > posts[2] > posts[3]
    expected = _softmax({1: 2.0, 2: 1.0, 3: 0.0}, 1.0)
    for k, v in expected.items():
        assert posts[k] == pytest.approx(v)
    assert pool.null_ids == []


@pytest.mark.asyncio
async def test_renormalize_clears_resolved_members_softmaxes_speculative():
    """After a grounding, resolved members (grounded/superseded) are cleared to
    NULL; only still-speculative members share the softmax (codex A4 review, P2)."""
    pool = _Pool(
        competes_with=[2, 3],
        scores_rows=[{"id": 1, "status": "grounded", "evidence_score": 3.0},
                     {"id": 2, "status": "speculative", "evidence_score": 1.0},
                     {"id": 3, "status": "superseded", "evidence_score": 0.5}],
    )
    await renormalize_competitor_posteriors(pool, 1, temperature=1.0)
    assert set(pool.null_ids) == {1, 3}          # resolved members cleared
    posts = dict(pool.updates)
    assert set(posts) == {2}                      # only the speculative one
    assert posts[2] == pytest.approx(1.0)         # alone in the live set


@pytest.mark.asyncio
async def test_renormalize_no_competitors_clears_posterior():
    pool = _Pool(competes_with=[])
    await renormalize_competitor_posteriors(pool, 7)
    assert pool.null_ids == [7]         # posterior cleared to NULL
    assert pool.updates == []


@pytest.mark.asyncio
async def test_renormalize_competes_with_none_clears_posterior():
    pool = _Pool(competes_with=None)    # JSONB NULL
    await renormalize_competitor_posteriors(pool, 7)
    assert pool.null_ids == [7]


@pytest.mark.asyncio
async def test_renormalize_parses_json_string_competes_with():
    """asyncpg may return JSONB as a string — the parser handles both."""
    pool = _Pool(
        competes_with="[2]",
        scores_rows=[{"id": 1, "status": "speculative", "evidence_score": 1.0},
                     {"id": 2, "status": "speculative", "evidence_score": 0.0}],
    )
    await renormalize_competitor_posteriors(pool, 1, temperature=1.0)
    assert set(dict(pool.updates)) == {1, 2}


# ── select_discriminating_experiment: info-gain selection (Slice C) ──────────
# Among competing hypothesis sets, verify the one that most reduces uncertainty: the
# front-runner of the highest-entropy (least-discriminated) competing set.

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
async def test_select_experiment_picks_frontrunner_of_max_entropy_set():
    rows = [
        # set A {1,2}: near-uniform → HIGH entropy (0.69); front-runner = 1
        {"id": 1, "posterior": 0.55, "competes_with": [2]},
        {"id": 2, "posterior": 0.45, "competes_with": [1]},
        # set B {3,4}: skewed → LOW entropy (0.33) → not chosen
        {"id": 3, "posterior": 0.9, "competes_with": [4]},
        {"id": 4, "posterior": 0.1, "competes_with": [3]},
    ]
    assert await select_discriminating_experiment(_FetchPool(rows)) == 1


@pytest.mark.asyncio
async def test_select_experiment_skips_sets_without_two_live_members():
    # competitor 99 is resolved (absent → no posterior) → only one live member → skip
    rows = [{"id": 5, "posterior": 1.0, "competes_with": [99]}]
    assert await select_discriminating_experiment(_FetchPool(rows)) is None


@pytest.mark.asyncio
async def test_select_experiment_parses_json_string_competes_with():
    rows = [{"id": 1, "posterior": 0.6, "competes_with": "[2]"},   # asyncpg may hand back str
            {"id": 2, "posterior": 0.4, "competes_with": "[1]"}]
    assert await select_discriminating_experiment(_FetchPool(rows)) == 1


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
