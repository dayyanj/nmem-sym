"""T048 + T049: surfacing-echo credit is correct and atomic.

T048 — a fully-unused surface must NOT get full LTP. Distinguished via `attributed_at`:
  used non-empty     → strong credit on used edges, light refresh on the rest;
  attributed, empty  → LIGHT refresh only (echo-back saw nothing used);
  not-yet-attributed → skipped while attribution is pending (echo on + has answer), else legacy.
T049 — the batch is claimed (FOR UPDATE SKIP LOCKED) and the edge writes + credited_at stamp are
one transaction, so a failed edge write rolls back with no stamped-but-uncredited row.
"""
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import config, plasticity                       # noqa: E402
from nmem_sym.plasticity import credit_surfacing              # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_SCHEMA = """
DROP TABLE IF EXISTS symbol_surfacing_ledger CASCADE;
DROP TABLE IF EXISTS symbol_hypotheses CASCADE;
DROP TABLE IF EXISTS symbol_edges CASCADE;
CREATE TABLE symbol_edges (
    id BIGSERIAL PRIMARY KEY, source_id BIGINT NOT NULL DEFAULT 0, target_id BIGINT NOT NULL DEFAULT 0,
    edge_type TEXT NOT NULL DEFAULT 'causes', ltp_score FLOAT NOT NULL DEFAULT 0,
    ltd_score FLOAT NOT NULL DEFAULT 0, weight FLOAT NOT NULL DEFAULT 0.5,
    myelinated BOOL NOT NULL DEFAULT FALSE, somatic_marker FLOAT, updated_at TIMESTAMPTZ DEFAULT NOW());
CREATE TABLE symbol_hypotheses (id BIGSERIAL PRIMARY KEY, path_edges JSONB NOT NULL DEFAULT '[]'::jsonb);
CREATE TABLE symbol_surfacing_ledger (
    id BIGSERIAL PRIMARY KEY, hypothesis_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    edge_ids JSONB NOT NULL DEFAULT '[]'::jsonb, used_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    outcome FLOAT, attributed_at TIMESTAMPTZ, produced_answer TEXT NOT NULL DEFAULT '',
    credited_at TIMESTAMPTZ, surfaced_at TIMESTAMPTZ NOT NULL DEFAULT NOW());
"""

_FULL = min(config.LTP_INCREMENT, config.settings.surfacing_credit_max_delta)
_LIGHT = min(config.LTP_INCREMENT * config.settings.surfacing_unused_refresh_factor,
             config.settings.surfacing_credit_max_delta)


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=3)
    await p.execute(_SCHEMA)
    try:
        yield p
    finally:
        await p.execute("DROP TABLE IF EXISTS symbol_surfacing_ledger CASCADE; "
                        "DROP TABLE IF EXISTS symbol_hypotheses CASCADE; "
                        "DROP TABLE IF EXISTS symbol_edges CASCADE")
        await p.close()


async def _edge(pool) -> int:
    return await pool.fetchval("INSERT INTO symbol_edges DEFAULT VALUES RETURNING id")


async def _hyp(pool, path_edges) -> int:
    return await pool.fetchval(
        "INSERT INTO symbol_hypotheses (path_edges) VALUES ($1::jsonb) RETURNING id",
        __import__("json").dumps(path_edges))


async def _ledger(pool, *, edge_ids, used_ids="[]", hypothesis_ids="[]", attributed=False,
                  produced_answer="ans", outcome=1.0) -> int:
    import json
    return await pool.fetchval(
        """INSERT INTO symbol_surfacing_ledger
           (hypothesis_ids, edge_ids, used_ids, outcome, attributed_at, produced_answer)
           VALUES ($1::jsonb, $2::jsonb, $3::jsonb, $4,
                   CASE WHEN $5 THEN NOW() ELSE NULL END, $6) RETURNING id""",
        json.dumps(hypothesis_ids) if isinstance(hypothesis_ids, list) else hypothesis_ids,
        json.dumps(edge_ids),
        json.dumps(used_ids) if isinstance(used_ids, list) else used_ids,
        outcome, attributed, produced_answer)


async def _ltp(pool, eid):
    return await pool.fetchval("SELECT ltp_score FROM symbol_edges WHERE id=$1", eid)


async def _credited(pool, lid):
    return await pool.fetchval("SELECT credited_at FROM symbol_surfacing_ledger WHERE id=$1", lid)


async def test_attributed_nothing_used_light_refresh_not_full(pool):
    """T048 core: echo-back ran and attributed NOTHING used → light refresh, NOT full credit."""
    e1, e2 = await _edge(pool), await _edge(pool)
    lid = await _ledger(pool, edge_ids=[e1, e2], used_ids="[]", attributed=True)
    await credit_surfacing(pool)
    assert await _ltp(pool, e1) == pytest.approx(_LIGHT)      # 0.025, NOT the full 0.1
    assert await _ltp(pool, e2) == pytest.approx(_LIGHT)
    assert await _credited(pool, lid) is not None


async def test_used_subset_full_used_light_unused(pool):
    e1, e2 = await _edge(pool), await _edge(pool)
    h1 = await _hyp(pool, [e1])
    lid = await _ledger(pool, edge_ids=[e1, e2], hypothesis_ids=[h1], used_ids=[h1], attributed=True)
    await credit_surfacing(pool)
    assert await _ltp(pool, e1) == pytest.approx(_FULL)       # used → full
    assert await _ltp(pool, e2) == pytest.approx(_LIGHT)      # surfaced-but-unused → light
    assert await _credited(pool, lid) is not None


async def test_pending_attribution_is_skipped(pool, monkeypatch):
    """A row WITH hypotheses, not yet attributed, echo on + has an answer → don't credit yet
    (wait for echo-back to say what was used)."""
    monkeypatch.setattr(config.settings, "surfacing_echo_enabled", True, raising=False)
    e1 = await _edge(pool)
    h1 = await _hyp(pool, [e1])
    lid = await _ledger(pool, edge_ids=[e1], hypothesis_ids=[h1], used_ids="[]",
                        attributed=False, produced_answer="ans")
    await credit_surfacing(pool)
    assert await _ltp(pool, e1) == pytest.approx(0.0)         # untouched
    assert await _credited(pool, lid) is None                 # left for the next pass


async def test_no_answer_falls_back_to_full_set(pool, monkeypatch):
    """No produced_answer → no attribution possible → legacy best-effort full-set credit."""
    monkeypatch.setattr(config.settings, "surfacing_echo_enabled", True, raising=False)
    e1, e2 = await _edge(pool), await _edge(pool)
    lid = await _ledger(pool, edge_ids=[e1, e2], used_ids="[]", attributed=False, produced_answer="")
    await credit_surfacing(pool)
    assert await _ltp(pool, e1) == pytest.approx(_FULL) and await _ltp(pool, e2) == pytest.approx(_FULL)
    assert await _credited(pool, lid) is not None


async def test_activation_only_row_not_stranded(pool, monkeypatch):
    """Codex P1: an activation-only surface (empty hypothesis_ids) has an answer but can NEVER be
    echo-attributed — it must NOT wait forever; it falls to full-set credit immediately."""
    monkeypatch.setattr(config.settings, "surfacing_echo_enabled", True, raising=False)
    e1 = await _edge(pool)
    lid = await _ledger(pool, edge_ids=[e1], hypothesis_ids="[]", used_ids="[]",
                        attributed=False, produced_answer="an activation-only answer")
    await credit_surfacing(pool)
    assert await _ltp(pool, e1) == pytest.approx(_FULL)       # credited now, not stranded
    assert await _credited(pool, lid) is not None


async def test_pending_rows_do_not_starve_creditable(pool, monkeypatch):
    """Codex P2: an OLDER pending-attribution row must not monopolize the oldest-first batch and
    starve a NEWER creditable row — pending rows are excluded from the credit query. With a batch
    of 1, the pending row would otherwise fill it; here the creditable row is still credited."""
    monkeypatch.setattr(config.settings, "surfacing_echo_enabled", True, raising=False)
    e_pending = await _edge(pool)                              # older, pending (has hyps, unattributed)
    hp = await _hyp(pool, [e_pending])
    await _ledger(pool, edge_ids=[e_pending], hypothesis_ids=[hp], used_ids="[]",
                  attributed=False, produced_answer="ans")
    e_ok = await _edge(pool)                                   # newer, creditable (attributed)
    lid_ok = await _ledger(pool, edge_ids=[e_ok], used_ids="[]", attributed=True)
    await credit_surfacing(pool, max_rows=1)                   # batch of 1 → starvation if not excluded
    assert await _ltp(pool, e_ok) == pytest.approx(_LIGHT)     # creditable row processed
    assert await _credited(pool, lid_ok) is not None
    assert await _ltp(pool, e_pending) == pytest.approx(0.0)   # pending row excluded, untouched


async def test_past_grace_unattributed_falls_back_to_full_set(pool, monkeypatch):
    """Codex P2: past the attribution grace (echo never attributed it — e.g. no vLLM backend, or
    echo disabled mid-flight), a hypothesis-bearing row is credited full-set rather than stalling
    permanently."""
    monkeypatch.setattr(config.settings, "surfacing_echo_enabled", True, raising=False)
    monkeypatch.setattr(config.settings, "surfacing_attribution_grace_hours", 6.0, raising=False)
    e1 = await _edge(pool)
    h1 = await _hyp(pool, [e1])
    lid = await _ledger(pool, edge_ids=[e1], hypothesis_ids=[h1], used_ids="[]",
                        attributed=False, produced_answer="ans")
    await pool.execute(                                        # age it past the 6h grace
        "UPDATE symbol_surfacing_ledger SET surfaced_at = NOW() - INTERVAL '10 hours' WHERE id=$1", lid)
    await credit_surfacing(pool)
    assert await _ltp(pool, e1) == pytest.approx(_FULL)        # fell back — no permanent stall
    assert await _credited(pool, lid) is not None


async def test_fractional_grace_still_holds_recent(pool, monkeypatch):
    """Codex P2: a FRACTIONAL grace (0.5h) must still hold a recent row — make_interval must use
    seconds, not integer-truncated hours (0.5h → 0 would fall through instantly)."""
    monkeypatch.setattr(config.settings, "surfacing_echo_enabled", True, raising=False)
    monkeypatch.setattr(config.settings, "surfacing_attribution_grace_hours", 0.5, raising=False)
    e1 = await _edge(pool)
    h1 = await _hyp(pool, [e1])
    lid = await _ledger(pool, edge_ids=[e1], hypothesis_ids=[h1], used_ids="[]",
                        attributed=False, produced_answer="ans")
    await pool.execute(                                        # 10 min old — well within the 30-min grace
        "UPDATE symbol_surfacing_ledger SET surfaced_at = NOW() - INTERVAL '10 minutes' WHERE id=$1", lid)
    await credit_surfacing(pool)
    assert await _ltp(pool, e1) == pytest.approx(0.0)         # still held (grace honored, not 0)
    assert await _credited(pool, lid) is None


async def test_atomic_rollback_on_edge_write_failure(pool, monkeypatch):
    """T049: a failed edge write rolls the whole batch back — no stamped-but-uncredited row, no
    partial edge change."""
    e1 = await _edge(pool)
    h1 = await _hyp(pool, [e1])
    lid = await _ledger(pool, edge_ids=[e1], hypothesis_ids=[h1], used_ids=[h1], attributed=True)

    async def _boom(*a, **k):
        raise RuntimeError("edge write failed")
    monkeypatch.setattr(plasticity, "apply_ltp", _boom)

    await credit_surfacing(pool)                              # fail-open: returns, does not raise
    assert await _ltp(pool, e1) == pytest.approx(0.0)         # rolled back — no partial credit
    assert await _credited(pool, lid) is None                 # NOT stamped
