"""T103 — run_times records EVERY real run against a REAL Postgres (not the mock pool).

runs_in_window (the value-per-cost denominator) counts run_times entries. Pre-fix, run_times was
appended ONLY in _RAN_SQL's ON CONFLICT UPDATE — the cold-start INSERT omitted it and
_RAN_UNMEASURED_SQL never appended at all — so a sequence of real runs undercounted the denominator,
overstating value-per-run and prolonging expensive generation. The undercount only shows across
MULTIPLE runs (runs_in_window floors at 1, masking a single run), so this drives three real runs
(cold-start measured → measured → unmeasured) and asserts all three are counted; a skip is not.
"""
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import config, gain_budget                    # noqa: E402
from nmem_sym.gain_budget import record_op_outcome, runs_in_window  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]


@pytest_asyncio.fixture
async def pool(monkeypatch):
    monkeypatch.setattr(config.settings, "dreamstate_gain_budget_enabled", True)
    monkeypatch.setattr(gain_budget, "_table_ready", False)   # force _ensure_table to re-run
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=3)
    await p.execute("DROP TABLE IF EXISTS dreamstate_op_gain CASCADE")
    try:
        yield p
    finally:
        await p.execute("DROP TABLE IF EXISTS dreamstate_op_gain CASCADE")
        await p.close()


async def test_run_times_counts_every_real_run(pool):
    op = "gen_test"
    await record_op_outcome(pool, op, ran=True, yield_count=3.0)   # cold-start MEASURED (INSERT)
    await record_op_outcome(pool, op, ran=True, yield_count=2.0)   # MEASURED (ON CONFLICT UPDATE)
    await record_op_outcome(pool, op, ran=True, yield_count=None)  # RAN-BUT-UNMEASURED
    # All three are real runs → the value-per-cost denominator must count 3 (pre-fix: 1).
    assert await runs_in_window(pool, op, 24) == 3

    # A SKIP is not a run — run_times must NOT grow.
    await record_op_outcome(pool, op, ran=False)
    assert await runs_in_window(pool, op, 24) == 3


async def test_cold_start_single_run_is_recorded(pool):
    # Even one run is recorded (the floor of 1 would mask an omission here, but assert the row too).
    op = "solo"
    await record_op_outcome(pool, op, ran=True, yield_count=1.0)
    n = await pool.fetchval(
        "SELECT jsonb_array_length(run_times) FROM dreamstate_op_gain WHERE op_name = $1", op)
    assert n == 1


async def test_unmeasured_cold_start_is_recorded(pool):
    # An op whose FIRST run is unmeasured (INSERT via _RAN_UNMEASURED_SQL) still records run_times.
    op = "unmeasured_first"
    await record_op_outcome(pool, op, ran=True, yield_count=None)
    n = await pool.fetchval(
        "SELECT jsonb_array_length(run_times) FROM dreamstate_op_gain WHERE op_name = $1", op)
    assert n == 1
    assert await runs_in_window(pool, op, 24) == 1
