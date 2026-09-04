"""
A4 — joint posterior over competing hypotheses.

Competing hypotheses previously held independent evidence scores. A4 maintains a
shared, normalised `posterior` (softmax of evidence_score) over each hypothesis's
competing set, re-normalised whenever any member gets evidence — the A=.54/B=.31/
C=.15 distribution that experiment-selection-by-discrimination (Slice C) needs.
Gated by NMEM_SYM_HYPOTHESIS_POSTERIOR (off → posterior stays NULL, no extra queries).
"""
import pytest

from nmem_sym.hypothesis import _softmax, renormalize_competitor_posteriors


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
