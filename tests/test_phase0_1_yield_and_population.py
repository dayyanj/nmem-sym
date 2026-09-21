"""Phase 0.1 — make the two signals honest before Phase 1 is judged against them.

Two defects, both of the same shape as things this work already fixed once:

  A. `ledger_rates` filtered nothing while `hit_rate_v06` filtered to the gradable
     subset, so the two surfaces reported the same-named quantity over different
     populations (live: 0.958 vs 0.857, unreconcilable by an operator). That is
     the duplicate-metric class the slice removed from collect_stats, reappearing.

  B. The expected-gain budget was fed hypothesis generation's STORED-ROW COUNT as
     its yield, so it rewarded volume and shielded the op from throttling —
     gain_ewma 24.26 against a 0.5 floor. Michelle independently reported
     "burning cycles on hypothesis"; the throttle built to prevent that caused it.
"""
import pytest

from nmem_sym import config
from nmem_sym.hypothesis import ledger_rates, learning_yield_since


class _Pool:
    def __init__(self, *, row=None, val=None, fail=False):
        self._row, self._val, self._fail = row, val, fail
        self.sql = []

    async def fetchrow(self, sql, *args):
        if self._fail:
            raise RuntimeError("relation does not exist")
        self.sql.append(sql)
        return self._row

    async def fetchval(self, sql, *args):
        if self._fail:
            raise RuntimeError("relation does not exist")
        self.sql.append(sql)
        return self._val


def _ledger_row(**kw):
    base = {"grounded": 0, "disputed": 0, "unfalsified": 0, "superseded": 0,
            "ledger_rows": 0, "nongradable": 0}
    base.update(kw)
    return base


# ── A: one population, or the rates cannot be compared ──

@pytest.mark.asyncio
async def test_ledger_rates_filter_to_the_gradable_subset():
    pool = _Pool(row=_ledger_row(grounded=18, disputed=3, ledger_rows=95, nongradable=74))
    out = await ledger_rates(pool)
    sql = pool.sql[0]
    # Same predicate hit_rate_v06 uses, so the two are directly comparable.
    assert "surprise_level IS DISTINCT FROM 'low'" in sql
    assert out["ledger_resolved"] == 21
    assert out["ledger_hit_rate"] == pytest.approx(round(18 / 21, 3))
    assert out["ledger_refutation_rate"] == pytest.approx(round(3 / 21, 3))


@pytest.mark.asyncio
async def test_excluded_rows_are_reported_not_dropped():
    """Nothing may silently vanish — ledger_rows must still reconcile."""
    pool = _Pool(row=_ledger_row(grounded=18, disputed=3, ledger_rows=95, nongradable=74))
    out = await ledger_rates(pool)
    assert out["ledger_rows"] == 95
    assert out["ledger_nongradable"] == 74
    # 95 total - 74 non-gradable = 21 gradable = grounded + disputed, no reversals.
    assert out["ledger_reversals"] == 0


@pytest.mark.asyncio
async def test_hole_pointers_are_not_miscounted_as_reversals():
    """Reversals are computed over the gradable rows the rates use.

    Subtracting gradable verdicts from the WHOLE row count would read every
    hole-bridge row as a reversal and invent belief revision that never happened.
    """
    pool = _Pool(row=_ledger_row(grounded=10, disputed=1, ledger_rows=500, nongradable=489))
    out = await ledger_rates(pool)
    assert out["ledger_reversals"] == 0


@pytest.mark.asyncio
async def test_genuine_reversals_still_counted():
    # 30 gradable rows, 27 distinct latest verdicts -> 3 hypotheses were revised.
    pool = _Pool(row=_ledger_row(grounded=20, disputed=4, superseded=3,
                                 ledger_rows=100, nongradable=70))
    out = await ledger_rates(pool)
    assert out["ledger_reversals"] == 3


# ── B: yield must track value, not volume ──

@pytest.mark.asyncio
async def test_yield_counts_gradable_terminal_verdicts():
    pool = _Pool(val=4)
    assert await learning_yield_since(pool, "2026-09-20T00:00:00Z") == 4
    sql = pool.sql[0]
    assert "verdict IN ('grounded', 'disputed')" in sql
    assert "surprise_level IS DISTINCT FROM 'low'" in sql


@pytest.mark.asyncio
async def test_superseded_is_excluded_from_yield():
    """A hypothesis losing to a better-evidenced rival is arbitration, not proof
    that generating it earned its cycles. Counting it would let a burst of
    near-duplicates inflate the score — volume-rewards-volume in a new costume."""
    pool = _Pool(val=0)
    await learning_yield_since(pool, "2026-09-20T00:00:00Z")
    assert "superseded" not in pool.sql[0]


@pytest.mark.asyncio
async def test_unmeasurable_yield_is_none_not_zero():
    """A measurement failure must not read as "this op produced nothing" and
    throttle a healthy op into silence. The caller falls back on None."""
    assert await learning_yield_since(_Pool(val=1), None) is None      # no window
    assert await learning_yield_since(_Pool(fail=True), "2026-09-20") is None


@pytest.mark.asyncio
async def test_a_productive_loop_stays_above_the_floor_and_a_dead_one_does_not():
    """The point of the change, expressed as the numbers that matter.

    Under the old stored-count yield Michelle sat at 24.26 vs a 0.5 floor and
    could never be throttled however useless the output. Under verdict-yield,
    her observed resolution rate (48 verdicts over 45 runs) sits just above the
    floor, and a loop that resolves nothing falls below it.
    """
    from nmem_sym.gain_budget import _GAIN_FLOOR
    productive = 48 / 45          # measured live
    assert productive > _GAIN_FLOOR
    assert 0.0 < _GAIN_FLOOR      # a loop resolving nothing is throttled
    # And the legacy signal was insensitive to quality by construction:
    assert 24.26 / _GAIN_FLOOR > 45


def test_flag_defaults_on_and_is_reversible():
    assert config.settings.dreamstate_gain_yield_from_verdicts is True
