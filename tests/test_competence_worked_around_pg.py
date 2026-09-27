"""T075 — the worked-around detection SQL against a REAL Postgres (the e2e mocks can't catch SQL bugs).

Exercises the EXACT recency + reason + availability query _competence_worked_around issues, against
throwaway tables. The load-bearing case (codex): a FRACTIONAL competence_workaround_ttl_days must be
honoured — make_interval(secs => ttl*86400), NOT the integer-truncating make_interval(days => ...),
which would collapse ttl=0.5 to 0 days and disable suspension entirely.
"""
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

# The EXACT query strings from bridge._competence_worked_around, with throwaway table names.
_GOALS_Q = """
    SELECT source_ref->>'for_capability' AS for_cap,
           source_ref->>'capability'     AS alt,
           MAX(resolved_at)              AS resolved_at
    FROM t075_goals
    WHERE source_type = 'workaround' AND status = 'achieved'
      AND COALESCE(source_ref->>'reason', 'competence') = 'competence'
      AND ($1 = '' OR owner_agent = $1)
      AND source_ref->>'for_capability' = ANY($2::text[])
      AND resolved_at IS NOT NULL
      AND resolved_at > NOW() - make_interval(secs => $3::float8 * 86400)
    GROUP BY 1, 2
"""
_AVAIL_Q = ("SELECT name FROM t075_reg "
            "WHERE availability = 'available' AND superseded_at IS NULL AND ($1 = '' OR agent_id = $1)")


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=3)
    await p.execute("""
        DROP TABLE IF EXISTS t075_goals CASCADE; DROP TABLE IF EXISTS t075_reg CASCADE;
        CREATE TABLE t075_goals (id BIGSERIAL PRIMARY KEY, source_type TEXT, status TEXT,
            source_ref JSONB NOT NULL DEFAULT '{}'::jsonb, owner_agent TEXT DEFAULT '',
            resolved_at TIMESTAMPTZ);
        CREATE TABLE t075_reg (name TEXT, availability TEXT DEFAULT 'available',
            superseded_at TIMESTAMPTZ, agent_id TEXT DEFAULT '');
    """)
    try:
        yield p
    finally:
        await p.execute("DROP TABLE IF EXISTS t075_goals CASCADE; DROP TABLE IF EXISTS t075_reg CASCADE")
        await p.close()


async def _seed(p, *, for_cap, alt, reason="competence", status="achieved",
                age_days=0.1, available=True):
    await p.execute(
        "INSERT INTO t075_goals (source_type, status, source_ref, owner_agent, resolved_at) "
        "VALUES ('workaround', $1, jsonb_build_object('for_capability',$2::text,'capability',$3::text,"
        "'reason',$4::text), '', NOW() - make_interval(secs => $5 * 86400))",
        status, for_cap, alt, reason, float(age_days))
    if available:
        await p.execute("INSERT INTO t075_reg (name, availability) VALUES ($1, 'available')", alt)


async def _detect(p, weak, ttl):
    """Reproduce the helper's two-read logic against the throwaway tables."""
    avail = {r["name"] for r in await p.fetch(_AVAIL_Q, "")}
    rows = await p.fetch(_GOALS_Q, "", list(weak), float(ttl))
    return {r["for_cap"] for r in rows if r["alt"] in avail}


async def test_recent_available_competence_workaround_detected(pool):
    await _seed(pool, for_cap="decompose", alt="repo_search", age_days=0.1)
    assert await _detect(pool, {"decompose"}, 7.0) == {"decompose"}


async def test_fractional_ttl_is_honoured(pool):
    # ttl=0.5d: a workaround 0.1d old is IN window; 1.0d old is OUT. The old make_interval(days=>0.5)
    # would truncate to 0 days and detect NEITHER — this asserts the fractional interval works.
    await _seed(pool, for_cap="in_win", alt="alt_a", age_days=0.1)
    await _seed(pool, for_cap="out_win", alt="alt_b", age_days=1.0)
    got = await _detect(pool, {"in_win", "out_win"}, 0.5)
    assert got == {"in_win"}


async def test_unavailable_alt_excluded(pool):
    await _seed(pool, for_cap="decompose", alt="dead_tool", age_days=0.1, available=False)
    assert await _detect(pool, {"decompose"}, 7.0) == set()


async def test_maintain_reason_excluded(pool):
    await _seed(pool, for_cap="decompose", alt="repo_search", reason="maintain", age_days=0.1)
    assert await _detect(pool, {"decompose"}, 7.0) == set()


async def test_non_achieved_workaround_excluded(pool):
    await _seed(pool, for_cap="decompose", alt="repo_search", status="pursuing", age_days=0.1)
    assert await _detect(pool, {"decompose"}, 7.0) == set()
