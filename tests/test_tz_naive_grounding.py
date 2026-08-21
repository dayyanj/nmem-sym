"""
Regression: grounding binds an aware symbol_* timestamp against nmem's naive
nmem_long_term_memory.created_at, which asyncpg rejects
("can't subtract offset-naive and offset-aware datetimes"). The `_naive` helper
strips tz from aware datetimes only, so the bound param matches nmem's naive
TIMESTAMP column — while leaving naive datetimes, strings (test mocks), and None
untouched.
"""
from datetime import datetime, timezone

import pytest

from nmem_sym.hypothesis import _naive as _naive_h
from nmem_sym.prediction import _naive as _naive_p


@pytest.mark.parametrize("_naive", [_naive_h, _naive_p])
def test_strips_tz_from_aware_only(_naive):
    aware = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    out = _naive(aware)
    assert out.tzinfo is None                    # aware → naive (the production fix)
    assert out == datetime(2026, 6, 1, 12, 0)    # same wall-clock (UTC preserved)


@pytest.mark.parametrize("_naive", [_naive_h, _naive_p])
def test_leaves_naive_and_nondatetime_untouched(_naive):
    naive = datetime(2026, 6, 1, 12, 0)
    assert _naive(naive) is naive                # already naive → unchanged
    assert _naive("2026-06-01") == "2026-06-01"  # test-mock strings → unchanged
    assert _naive(None) is None                  # None → unchanged (no crash)
