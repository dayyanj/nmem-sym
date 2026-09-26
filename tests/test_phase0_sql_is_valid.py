"""Every SQL string Phase 0 ships must actually parse.

Why this file exists. The Phase 0 metric helpers are covered by fast unit tests
that drive them through a fake pool, and that fake matches SQL by SUBSTRING —
so it happily accepts a query Postgres would reject. A malformed `ledger_rates`
query shipped twice under that regime: once unvalidated, and once as a trailing
comma left behind by removing two columns. Both times every test passed, the
helper's own try/except swallowed the error at debug level, and the entire
ledger surface — the one the docs tell operators to PREFER, because it is the
retention-neutral one — silently reported 0/None.

The defect class is "observability that fails silently", which is precisely what
this whole slice exists to eliminate. A fake pool cannot catch it, so this file
takes the opposite approach: it CAPTURES the query strings the module actually
issues and hands each one to a real Postgres for parse + plan, without
executing it. It asserts nothing about results — only that the SQL is real.

Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres, mirroring
nmem-sym's existing real-DB test convention (see test_drive_backoff.py).
"""
import asyncio
import os
from datetime import datetime, timezone

import pytest

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import hypothesis as H  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
]


class _CapturingPool:
    """Records every SQL string, returning shapes that let callers PROCEED.

    The return values matter as much as the capture. An earlier version
    returned [] from fetch(), which made live_edge_vocabulary() yield an empty
    set — so unfalsifiable_predicate_rate() short-circuited and NEVER ISSUED
    its own query. That query was therefore invisible to this validator, and a
    syntax error injected into it passed the entire suite: the exact blind spot
    this file exists to close, reproduced inside the fix for it.

    So every stub returns the minimum shape that keeps its caller walking
    forward, and test_capture_is_exhaustive below fails if a known query stops
    appearing.
    """

    def __init__(self):
        self.sql: list[tuple[str, tuple]] = []

    async def fetch(self, sql, *args):
        self.sql.append((sql, args))
        if "DISTINCT edge_type" in sql:
            # Non-empty, or unfalsifiable_predicate_rate never runs its query.
            return [{"edge_type": "causes"}]
        if "SELECT id, description" in sql:
            # supersede_competitors' speculative-competitor fetch (T014); must be
            # non-empty or it returns before its UPDATE ... RETURNING id.
            return [{"id": 2, "description": "d2"}, {"id": 3, "description": "d3"}]
        if "RETURNING id" in sql:
            return [{"id": 1}]
        return []

    async def fetchrow(self, sql, *args):
        self.sql.append((sql, args))
        if "competes_with" in sql:
            # Non-empty (with description for the T014 gate), or
            # supersede_competitors returns before its UPDATE.
            return {"description": "winner", "competes_with": [2, 3]}
        return None

    async def fetchval(self, sql, *args):
        self.sql.append((sql, args))
        return 0

    async def execute(self, sql, *args):
        self.sql.append((sql, args))
        return "INSERT 0 0"


async def _capture_all() -> list[tuple[str, tuple]]:
    """Drive every Phase 0 query at least once and collect the SQL."""
    pool = _CapturingPool()
    await H.hypothesis_stats(pool)          # fans out to every metric helper
    await H.ledger_rates(pool)
    await H.record_verdicts_bulk(pool, [1, 2], "grounded")
    await H.update_hypothesis_status(pool, 1, "grounded")
    # T014: with the default exclusivity gate on and no LLM in this harness,
    # supersede_competitors would conservatively supersede nothing and never
    # issue its UPDATE. Exercise the pre-T014 supersede-all path so the UPDATE
    # SQL is still captured and validated.
    _prev = H.config.settings.hypothesis_supersession_requires_exclusivity
    H.config.settings.hypothesis_supersession_requires_exclusivity = False
    try:
        await H.supersede_competitors(pool, 1)  # its UPDATE ... RETURNING id
    finally:
        H.config.settings.hypothesis_supersession_requires_exclusivity = _prev
    await H.learning_yield_rate(pool, window_hours=48)
    return pool.sql


# Fingerprints of every statement this slice ships or modified. If a helper
# short-circuits and stops issuing its query, the validator silently stops
# covering it — which already happened once. Assert coverage explicitly.
_MUST_CAPTURE = [
    "DISTINCT edge_type",                      # live_edge_vocabulary
    "expected_edge_type",                      # unfalsifiable_predicate_rate
    "source_journal_id",                       # self_confirmation_stats
    "node_type LIKE 'self%'",                  # self_model_endpoint_rate
    "symbol_hypothesis_verdicts",              # ledger_rates + the writer
    "DISTINCT ON (hypothesis_id)",             # the precedence collapse
    "INSERT INTO symbol_hypothesis_verdicts",  # record_verdicts_bulk
    "UPDATE symbol_hypotheses",                # update_hypothesis_status
    "SELECT id, description",                   # supersede_competitors' comp fetch (T014)
    "RETURNING id",                            # supersede_competitors
    "verdict IN ('grounded', 'disputed')",     # learning_yield_since (Phase 0.1)
    "nongradable",                             # ledger_rates gradable accounting
]


async def _schema(conn):
    """Apply the shipped schema so the queries have tables to bind against."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(H.__file__)))
    root = os.path.join(here, "nmem_sym")
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with open(os.path.join(root, "schema.sql")) as f:
        await conn.execute(f.read())
    # The self-confirmation metric reads nmem's LTM table, which lives in the
    # host schema. Minimal stand-in: only the columns the query names.
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS nmem_long_term_memory (
            id BIGSERIAL PRIMARY KEY,
            source_journal_id INTEGER,
            content TEXT,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)


async def test_every_shipped_query_parses_and_plans():
    captured = await _capture_all()
    assert captured, "captured no SQL — the helpers did not run"

    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)
        failures = []
        for i, (sql, args) in enumerate(captured):
            if not sql.strip():
                continue
            try:
                # PREPARE parses, binds and plans without executing. This is
                # what a substring-matching fake can never do.
                stmt = await conn.prepare(sql)
                assert stmt is not None
            except Exception as e:  # noqa: BLE001 — collect all, report together
                failures.append(f"\n--- query #{i} ({type(e).__name__}: {e}) ---\n{sql}")
        assert not failures, (
            f"{len(failures)} of {len(captured)} shipped queries do not parse:"
            + "".join(failures))
    finally:
        await conn.close()


async def test_capture_is_exhaustive():
    """Every shipped statement must actually reach the validator.

    Without this, a helper that returns early leaves its query unvalidated and
    nothing says so. That is how a trailing-comma syntax error survived a full
    green suite.
    """
    captured = " || ".join(sql for sql, _ in await _capture_all())
    missing = [f for f in _MUST_CAPTURE if f not in captured]
    assert not missing, (
        f"these statements were never issued, so they are UNVALIDATED: {missing}")


async def test_ledger_rates_reports_unavailable_when_its_query_fails():
    """The flag that would have made the shipped syntax error loud.

    A fail-open returning hard zeros is indistinguishable from an empty
    ledger — that is what kept a broken query invisible.
    """
    class _Broken:
        async def fetchrow(self, sql, *args):
            raise RuntimeError('syntax error at or near "FROM"')

    out = await H.ledger_rates(_Broken())
    assert out["ledger_unavailable"] is True
    assert out["ledger_hit_rate"] is None


async def test_ledger_rates_clears_unavailable_on_a_real_read():
    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)

        class _RealPool:
            async def fetchrow(self, sql, *args):
                return await conn.fetchrow(sql, *args)

        out = await H.ledger_rates(_RealPool())
        assert out["ledger_unavailable"] is False, (
            "the shipped ledger_rates query did not execute against real Postgres")
        # Deliberately NOT asserting ledger_rows == 0: a reused DSN may hold
        # rows from an earlier run, and failing there would blame a broken
        # query for leftover data. What matters is that the read SUCCEEDED.
        assert isinstance(out["ledger_rows"], int)
    finally:
        await conn.close()


async def test_one_malformed_row_cannot_lose_a_whole_batch_of_verdicts():
    """A bad path_nodes must not abort the INSERT for its neighbours.

    ::bigint on a non-numeric element raises "invalid input syntax for type
    bigint", which aborts the whole statement — verified 3 ids in, 0 ledger
    rows out. The ledger is append-only with no retry, so those verdicts would
    be lost permanently. Malformed rows must be classified NULL, not fatal.
    """
    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)
        await conn.execute("DELETE FROM symbol_hypothesis_verdicts")
        await conn.execute("DELETE FROM symbol_hypotheses")
        await conn.execute("""
            INSERT INTO symbol_hypotheses (id, description, path_nodes, status)
            VALUES (1, 'good',        '[1,2]'::jsonb,       'grounded'),
                   (2, 'non-numeric', '["a","b"]'::jsonb,   'grounded'),
                   (3, 'null endp',   '[null,2]'::jsonb,    'grounded'),
                   (4, 'not array',   '{"a":1}'::jsonb,     'grounded'),
                   (5, 'also good',   '[3,4]'::jsonb,       'grounded')
        """)

        class _RealPool:
            async def execute(self, sql, *args):
                return await conn.execute(sql, *args)

        written = await H.record_verdicts_bulk(_RealPool(), [1, 2, 3, 4, 5], "grounded")
        assert written == 5, "a malformed neighbour swallowed the batch"

        rows = await conn.fetch(
            "SELECT hypothesis_id, endpoint_class FROM symbol_hypothesis_verdicts "
            "ORDER BY hypothesis_id")
        got = {r["hypothesis_id"]: r["endpoint_class"] for r in rows}
        assert set(got) == {1, 2, 3, 4, 5}
        # The three malformed shapes are unknown, never folded into 'domain'.
        assert got[2] is None and got[3] is None and got[4] is None
    finally:
        await conn.close()


async def test_read_side_metrics_survive_a_malformed_row():
    """The READ side must survive what the write side survives.

    This is the gap that let a real defect through three review rounds. The
    fixture above proves record_verdicts_bulk is resilient, but the metrics
    that READ these rows had their own guard —
    `jsonb_typeof(x)='array' AND jsonb_array_length(x) …` in a WHERE clause —
    which LOOKS equivalent and is not: Postgres does not guarantee
    short-circuit AND there and empirically evaluates both quals, so one
    malformed row raised and took the metric dark deployment-wide. PREPARE
    cannot catch it because it fails at execution, not plan time, and the fake
    pool cannot catch it because it never runs SQL. Only this shape can.
    """
    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)
        await conn.execute("DELETE FROM symbol_hypotheses")
        await conn.execute("""
            INSERT INTO symbol_nodes (id, label, node_type, normalized_label)
            VALUES (1, 'self thing', 'self_coverage', 'self thing'),
                   (2, 'real thing', 'entity', 'real thing')
            ON CONFLICT DO NOTHING
        """)
        await conn.execute("""
            INSERT INTO symbol_hypotheses
                (id, description, path_nodes, evidence_ids, status, surprise_level)
            VALUES
                (1, 'well formed',  '[1,2]'::jsonb,    '[1]'::jsonb,     'grounded', 'moderate'),
                -- each of these poisoned a read-side metric deployment-wide
                (2, 'pn not array', '{"a":1}'::jsonb,  '[]'::jsonb,      'grounded', 'moderate'),
                (3, 'ev not array', '[1,2]'::jsonb,    '{"b":2}'::jsonb, 'grounded', 'moderate'),
                (4, 'pn scalar',    '7'::jsonb,        '[]'::jsonb,      'speculative', 'moderate')
        """)

        class _RealPool:
            async def fetch(self, sql, *args):
                return await conn.fetch(sql, *args)

            async def fetchrow(self, sql, *args):
                return await conn.fetchrow(sql, *args)

            async def fetchval(self, sql, *args):
                return await conn.fetchval(sql, *args)

        pool = _RealPool()

        # self_confirmation_stats: the Phase-1 ACCEPTANCE metric. A permanent
        # `unavailable` here would read as a PASS.
        sc = await H.self_confirmation_stats(pool)
        assert sc["unavailable"] is False, (
            "one malformed evidence_ids row took the acceptance metric dark")

        # self_model_endpoint_rate must classify the good row, not go None.
        rate, count, total, unresolvable = await H.self_model_endpoint_rate(pool)
        assert total is not None, "one malformed path_nodes nulled the metric"
        # Rows 1 and 3 both have a well-formed path_nodes of [1,2] (row 3's
        # malformed field is evidence_ids), so two rows are classifiable and
        # both touch node 1, which is self_coverage. Rows 2 and 4 are excluded
        # by the guard rather than aborting the query.
        assert total == 2 and count == 2 and rate == 1.0
        # Rows 2 and 4 (non-array and scalar path_nodes) are excluded from the
        # rate but still ACCOUNTED FOR. Previously they vanished from both
        # numbers, so nothing said the metric had skipped anything.
        assert unresolvable == 2
        assert total + unresolvable == 4, "every row must be accounted for"

        # And the whole stats surface must come back populated.
        stats = await H.hypothesis_stats(pool)
        assert stats["self_model_endpoint_rate"] == 1.0
        assert stats["self_confirmation_unavailable"] is False
    finally:
        await conn.close()


async def test_a_skip_cannot_shrink_the_yield_window():
    """The starvation bug, against a real database.

    `updated_at` moves on every touch including a skip. Windowing the lagging
    yield on it meant: run at T, skip at T+1s, and the window for the forced
    re-measurement became 1 second — so it measured ~0 verdicts, folded that
    into the EWMA and re-skipped. `_MAX_SKIPS` is the only escape from
    starvation and it defeated itself.

    Unit tests with a fake pool assert the SQL SHAPE; only a real database
    proves the two timestamps actually diverge.
    """
    from nmem_sym import gain_budget as G
    from nmem_sym.gain_budget import last_run_at, record_op_outcome

    conn = await asyncpg.connect(_DSN)
    try:
        await conn.execute("DROP TABLE IF EXISTS dreamstate_op_gain")
        # _table_ready is a module-level cache: without resetting it, _ensure_table
        # short-circuits and every write lands on the table we just dropped (errors
        # swallowed as best-effort). Worth knowing in production too — the cache
        # does not self-heal if the table disappears under a running process.
        G._table_ready = False

        class _P:
            async def execute(self, sql, *args):
                return await conn.execute(sql, *args)

            async def fetchval(self, sql, *args):
                return await conn.fetchval(sql, *args)

            async def fetchrow(self, sql, *args):
                return await conn.fetchrow(sql, *args)

        pool = _P()
        await record_op_outcome(pool, "op", ran=True, yield_count=5)
        ran_at = await last_run_at(pool, "op")
        assert ran_at is not None

        await asyncio.sleep(1.1)
        for _ in range(3):
            await record_op_outcome(pool, "op", ran=False)

        after_skips = await last_run_at(pool, "op")
        assert after_skips == ran_at, (
            "skips moved the run window — the forced re-measurement would "
            "measure a near-empty window and starve the op")

        # updated_at DID move, which is what made the old implementation wrong.
        updated = await conn.fetchval(
            "SELECT updated_at FROM dreamstate_op_gain WHERE op_name = 'op'")
        assert updated > ran_at

        # And an unmeasured run advances the window without touching the average.
        before = await conn.fetchval(
            "SELECT gain_ewma FROM dreamstate_op_gain WHERE op_name = 'op'")
        await record_op_outcome(pool, "op", ran=True, yield_count=None)
        after = await conn.fetchval(
            "SELECT gain_ewma FROM dreamstate_op_gain WHERE op_name = 'op'")
        assert after == before
        assert await last_run_at(pool, "op") > ran_at
    finally:
        await conn.close()


async def test_changing_the_yield_basis_discards_the_stale_average():
    """Otherwise the fix is inert for days on the deployment that motivated it.

    gain_ewma is an EWMA, and ON CONFLICT deliberately blends rather than
    replaces. Michelle's stored 24.26 was denominated in STORED ROWS per cycle;
    under verdict-yield a healthy value is ~1. Blending meant ~11 measured
    zero-yield runs — about 12 nights at one dreamstate session per day — before
    the average fell below the 0.5 floor. The throttle fix would not have bitten
    for a fortnight.

    A basis change must therefore REPLACE the average and restart the warm-up,
    and only a real database proves the CASE does that.
    """
    from nmem_sym import gain_budget as G
    from nmem_sym.gain_budget import record_op_outcome, should_run_op

    conn = await asyncpg.connect(_DSN)
    try:
        await conn.execute("DROP TABLE IF EXISTS dreamstate_op_gain")
        G._table_ready = False

        class _P:
            async def execute(self, sql, *args):
                return await conn.execute(sql, *args)

            async def fetchval(self, sql, *args):
                return await conn.fetchval(sql, *args)

            async def fetchrow(self, sql, *args):
                return await conn.fetchrow(sql, *args)

        pool = _P()

        # Michelle's actual state: a big average in the OLD units.
        for _ in range(6):
            await record_op_outcome(pool, "hypothesis_generation", ran=True,
                                    yield_count=24.26,
                                    yield_basis=G._YIELD_BASIS_ROWS)
        old = await conn.fetchval(
            "SELECT gain_ewma FROM dreamstate_op_gain "
            "WHERE op_name = 'hypothesis_generation'")
        assert old > 20, old

        # First measurement in the NEW units: a realistic verdict count.
        await record_op_outcome(pool, "hypothesis_generation", ran=True,
                               yield_count=1.0,
                               yield_basis=G._YIELD_BASIS_VERDICTS)
        row = await conn.fetchrow(
            "SELECT gain_ewma, runs, yield_basis FROM dreamstate_op_gain "
            "WHERE op_name = 'hypothesis_generation'")
        assert row["gain_ewma"] == 1.0, (
            f"stale average blended in: {row['gain_ewma']} — the fix would be "
            "inert for days")
        assert row["runs"] == 1, "a basis change must restart the warm-up"
        assert row["yield_basis"] == G._YIELD_BASIS_VERDICTS

        # Warm-up then protects the op from a throttle decided on one sample.
        assert await should_run_op(pool, "hypothesis_generation") is True

        # Same basis from here on blends normally.
        await record_op_outcome(pool, "hypothesis_generation", ran=True,
                               yield_count=0.0,
                               yield_basis=G._YIELD_BASIS_VERDICTS)
        blended = await conn.fetchval(
            "SELECT gain_ewma FROM dreamstate_op_gain "
            "WHERE op_name = 'hypothesis_generation'")
        assert 0.0 < blended < 1.0, blended
    finally:
        await conn.close()


async def test_learning_yield_executes_and_filters_as_documented():
    """PREPARE proves the SQL parses; only execution proves the binds work.

    `$3::text[]` (shape) and `$4::text` (producer prefix) had no real-execution
    coverage, against this file's own stated thesis.
    """
    from nmem_sym.hypothesis import learning_yield_rate

    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)
        await conn.execute("DELETE FROM symbol_hypothesis_verdicts")
        await conn.execute("DELETE FROM symbol_hypotheses")
        await conn.execute("""
            INSERT INTO symbol_hypotheses (id, description, seed_query, status) VALUES
                (1, 'dreamstate one', '[dreamstate:7:thing]', 'grounded'),
                (2, 'dreamstate two', '[dreamstate:8:thing]', 'disputed'),
                (3, 'host query',     'what causes X?',       'grounded'),
                (4, 'no seed',        NULL,                   'grounded')
        """)
        await conn.execute("""
            INSERT INTO symbol_hypothesis_verdicts
                (hypothesis_id, hypothesis_type, verdict, surprise_level, decided_at)
            VALUES
                (1, 'path_bridge', 'grounded',   'moderate', NOW() - interval '1 hour'),
                (2, 'path_bridge', 'disputed',   'moderate', NOW() - interval '1 hour'),
                (3, 'path_bridge', 'grounded',   'moderate', NOW() - interval '1 hour'),
                (4, 'path_bridge', 'grounded',   'moderate', NOW() - interval '1 hour'),
                (1, 'path_bridge', 'superseded', 'moderate', NOW() - interval '1 hour')
        """)

        class _P:
            async def fetchval(self, sql, *args):
                return await conn.fetchval(sql, *args)

        pool = _P()
        # A real datetime, not a str: asyncpg binds timestamptz from datetime and
        # raises DataError on a str, which learning_yield_since swallows into None.
        # The unit-test fake accepted a str and so documented a call shape that
        # cannot work against a real database.
        since = datetime(2026, 1, 1, tzinfo=timezone.utc)

        # Producer-scoped: only the two [dreamstate: rows, and superseded excluded.
        assert await learning_yield_rate(
            pool, hypothesis_types=["path_bridge"],
            seed_query_prefix="[dreamstate:") == 2

        # Unscoped sees the host-query and NULL-seed rows too.
        assert await learning_yield_rate(
            pool, hypothesis_types=["path_bridge"]) == 4

        # A shape nothing carries yields nothing.
        assert await learning_yield_rate(
            pool, hypothesis_types=["abductive"]) == 0

        # Hole-bridge rows (surprise_level='low') never count.
        await conn.execute(
            "UPDATE symbol_hypothesis_verdicts SET surprise_level = 'low'")
        assert await learning_yield_rate(
            pool, hypothesis_types=["path_bridge"]) == 0
    finally:
        await conn.close()


async def test_enrichment_deepens_one_assessment_instead_of_orphaning_it():
    """The orphaning bug, against a real database.

    Live on Michelle: one canonical `self_limitation` at groundedness 11 beside
    ELEVEN abandoned rows each stuck at 1, because enrichment rewrote
    `normalized_label` — half the upsert key — so the next cycle inserted a
    replacement rather than matching. Source-level tests cannot show this; only
    running the upsert and the enrichment in sequence can.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _schema(conn)
        # Other tests in this file insert EXPLICIT ids without advancing the
        # sequence, so a plain INSERT here collides on the pkey. Clear the table
        # and realign the sequence rather than depend on execution order.
        await conn.execute("DELETE FROM symbol_edges")
        await conn.execute("DELETE FROM symbol_hypothesis_verdicts")
        await conn.execute("DELETE FROM symbol_hypotheses")
        # symbol_predictions.outcome_node_id references symbol_nodes with NO
        # ACTION, so it must be cleared first or a test that happens to populate
        # it earlier makes this DELETE throw.
        await conn.execute("DELETE FROM symbol_predictions")
        await conn.execute("DELETE FROM symbol_nodes")
        await conn.execute(
            "SELECT setval(pg_get_serial_sequence('symbol_nodes', 'id'), "
            "GREATEST(COALESCE((SELECT MAX(id) FROM symbol_nodes), 0), 1))")

        class _Embedder:
            def embed(self, text):
                return [0.0] * 384

        class _P:
            async def execute(self, sql, *a):
                return await conn.execute(sql, *a)

            async def fetch(self, sql, *a):
                return await conn.fetch(sql, *a)

            async def fetchval(self, sql, *a):
                return await conn.fetchval(sql, *a)

            async def fetchrow(self, sql, *a):
                return await conn.fetchrow(sql, *a)

        pool, emb = _P(), _Embedder()

        # A limitation with the domain in source_ids, as derive_assessments writes it.
        await conn.execute(
            """
            INSERT INTO symbol_nodes
                (label, node_type, normalized_label, embedding, groundedness,
                 source_ids, salience)
            VALUES ('I struggle with concept predictions', 'self_limitation',
                    'i struggle with concept predictions', $1::vector, 1,
                    '[{"tier":"self_model","domain":"concept"}]'::jsonb, 0.9)
            """,
            str([0.0] * 384))
        # Thin 'concept' coverage so the synthesis finds real causal factors.
        for i in range(3):
            await conn.execute(
                """
                INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding)
                VALUES ($1, 'concept', $1, $2::vector)
                """,
                f"thing {i}", str([0.0] * 384))

        before = await conn.fetchval(
            "SELECT label FROM symbol_nodes WHERE node_type = 'self_limitation'")

        # Three enrichment cycles, as three nightly runs would do.
        for _ in range(3):
            await SM.synthesize_causal_self_understanding(pool, emb)

        rows = await conn.fetch(
            "SELECT label, metadata FROM symbol_nodes WHERE node_type = 'self_limitation'")
        assert len(rows) == 1, (
            f"enrichment minted {len(rows)} rows; it must deepen ONE assessment")
        assert rows[0]["label"] == before, "the identity must not move"
        assert "BECAUSE" not in rows[0]["label"], (
            "the causal clause must not re-enter the label — 24 of them accumulated live")

        meta = rows[0]["metadata"]
        if isinstance(meta, str):
            import json as _j
            meta = _j.loads(meta)
        assert meta.get("causal_factors"), "the factors must still be captured"
        assert "because" in meta
    finally:
        await conn.close()


# ── Introspection quality, at execution time ────────────────────────────────
#
# The three items below were all found on live data and none of them is visible
# to a fake pool: a regex exclusion inside a WHERE, a stem built from three
# nested regexp_replace calls, and an UPDATE guarded by a correlated EXISTS.
# Each needs rows and a real planner.

async def _migrations(conn):
    """Apply every shipped migration, in order, and RAISE on ANY failure.

    `schema.sql` is not the whole schema: columns added by migration — e.g.
    `symbol_predictions.expected_by` — are missing without this, and
    `run_retention` sweeps tables far beyond the one under test.

    The first version discarded every exception while its docstring claimed to
    collect them, so a syntax error in a migration would have passed unnoticed —
    a review caught that. The second allowlisted "host-owned" tables, which was
    dead tolerance: measured against a clean throwaway database, ZERO migrations
    fail, so any allowlist can only ever hide a real defect. If a future migration
    genuinely cannot apply here, make it idempotent or guard it in the migration
    itself rather than teaching this helper to look away.
    """
    here = os.path.dirname(os.path.dirname(os.path.abspath(H.__file__)))
    mdir = os.path.join(here, "nmem_sym", "migrations")
    if not os.path.isdir(mdir):
        return
    for name in sorted(os.listdir(mdir)):
        if not name.endswith(".sql"):
            continue
        with open(os.path.join(mdir, name)) as f:
            sql = f.read()
        try:
            await conn.execute(sql)
        except Exception as e:  # noqa: BLE001 — re-raised with the migration named
            raise AssertionError(
                f"migration {name} failed against a clean throwaway database: "
                f"{type(e).__name__}: {e}"
            ) from e


async def _fresh(conn):
    """Empty graph, migrations applied, id sequence realigned.

    Other tests in this file insert EXPLICIT ids without advancing the sequence,
    so a plain INSERT collides on the pkey depending on execution order.

    ORDER MATTERS: rows are cleared BEFORE the migrations run. Migrations that
    build a unique index fail against rows another test left behind, and with
    `_migrations` now raising rather than swallowing, that surfaced as
    `001_initial_schema.sql` failing on `idx_symbol_nodes_unique` — a test-order
    dependency the old silent version hid completely.
    """
    await _schema(conn)
    await _clear(conn)
    await _migrations(conn)
    await _clear(conn)
    await conn.execute(
        "SELECT setval(pg_get_serial_sequence('symbol_nodes', 'id'), "
        "GREATEST(COALESCE((SELECT MAX(id) FROM symbol_nodes), 0), 1))")


async def _clear(conn):
    """Delete every graph row, respecting FK order."""
    await conn.execute("DELETE FROM symbol_edges")
    await conn.execute("DELETE FROM symbol_hypothesis_verdicts")
    await conn.execute("DELETE FROM symbol_hypotheses")
    await conn.execute("DELETE FROM symbol_predictions")
    await conn.execute("DELETE FROM symbol_nodes")


class _Pool:
    """A single connection dressed as a pool.

    `acquire`/`release` exist because the back-fill now takes an advisory lock and
    merges inside a transaction — a review reproduced both a crash losing
    groundedness and two startups double-counting it.
    """

    def __init__(self, conn):
        self._c = conn

    def acquire(self):
        conn = self._c

        class _Ctx:
            async def __aenter__(self):
                return conn

            async def __aexit__(self, *exc):
                return False

        return _Ctx()

    async def release(self, conn):
        return None

    async def execute(self, sql, *a):
        return await self._c.execute(sql, *a)

    async def fetch(self, sql, *a):
        return await self._c.fetch(sql, *a)

    async def fetchval(self, sql, *a):
        return await self._c.fetchval(sql, *a)

    async def fetchrow(self, sql, *a):
        return await self._c.fetchrow(sql, *a)


async def _seed_cluster_graph(conn):
    """Goal-bookkeeping nodes and content nodes, returning (goal_ids, content_ids).

    The goal nodes share ONE embedding, so if the exclusion fails they are
    guaranteed to cluster — the test cannot pass by the clustering happening to
    miss them.
    """
    goal_vec = str([1.0] + [0.0] * 383)
    content_vec = str([0.0, 1.0] + [0.0] * 382)
    goal_ids, content_ids = [], []
    for gid in (102, 334, 515, 37):
        goal_ids.append(await conn.fetchval(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness)
               VALUES ($1, 'event', $2, $3::vector, 9) RETURNING id""",
            f"failure of Goal #{gid}", f"failure of goal #{gid}", goal_vec))
    for name in ("pasta sauce", "pasta recipe", "pasta dough",
                 "goal_priorities",
                 # World knowledge that MENTIONS a numbered goal. A review found
                 # the unanchored first pattern excluded this.
                 "UN Sustainable Development Goal #3"):
        content_ids.append(await conn.fetchval(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness)
               VALUES ($1, 'concept', $1, $2::vector, 5) RETURNING id""",
            name, content_vec))
    return goal_ids, content_ids


async def test_goal_keyed_nodes_never_become_a_cluster_label():
    """A cluster label becomes a self-assessment's DOMAIN.

    Live on Michelle, `event`/`concept` nodes labelled `failure of Goal #515` —
    one per goal id — clustered together, and that label was reused as a domain,
    minting `I'm good at predicting Goal #334 failure outcomes` AND `I have sparse
    coverage of Goal #334 failure`, per goal. SELF_NODE_TYPES cannot catch them:
    the source nodes are world nodes.
    """
    pytest.importorskip("scipy")
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        goal_ids, content_ids = await _seed_cluster_graph(conn)

        clusters = await SM.cluster_concept_nodes(_Pool(conn), goal_ids + content_ids)
        assert clusters, "nothing clustered — the assertions below prove nothing"

        for c in clusters:
            assert "goal #" not in c["label"].lower(), (
                f"cluster label {c['label']!r} becomes a self-assessment domain")
        clustered = {i for c in clusters for i in c["node_ids"]}
        # The exclusion must not be so wide that it drops content. `goal_priorities`
        # and the SDG label both MENTION goals and are both real knowledge.
        for cid, label in zip(content_ids[3:], ("goal_priorities",
                                               "UN Sustainable Development Goal #3")):
            assert cid in clustered, (
                f"the exclusion is too wide — it dropped content node {label!r}")
    finally:
        await conn.close()


async def test_a_mixed_cluster_keeps_goal_nodes_but_is_never_named_by_one():
    """The review scenario that made membership-exclusion wrong.

    A cluster holds ordinary outcomes AND goal-shaped ones. Excluding the
    goal-shaped nodes removes them from the cluster's prediction statistics, so
    accuracy moves from 5/20 = 0.25 (a limitation) to 5/5 = 1.0 (a capability):
    the exclusion does not withhold an assessment, it INVERTS one. A pattern that
    cannot prove a label is internal bookkeeping must never be able to do that.

    So membership is complete, and only the representative LABEL is screened.
    """
    pytest.importorskip("scipy")
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        one = str([1.0] + [0.0] * 383)   # one embedding: everything co-clusters
        ids, goal_ids = [], []
        for label, grounded in [("release planning", 9), ("sprint scope", 8),
                                ("roadmap", 7)]:
            ids.append(await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness)
                   VALUES ($1, 'concept', $1, $2::vector, $3) RETURNING id""",
                label, one, grounded))
        # MORE grounded than the content, so an unscreened representative pick
        # would choose one of these.
        for gid in (7, 8, 9):
            nid = await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness)
                   VALUES ($1, 'event', $2, $3::vector, 20) RETURNING id""",
                f"failure of Goal #{gid}", f"failure of goal #{gid}", one)
            goal_ids.append(nid)
            ids.append(nid)

        clusters = await SM.cluster_concept_nodes(_Pool(conn), ids)
        assert len(clusters) == 1, f"expected one cluster, got {clusters}"
        c = clusters[0]
        assert "goal #" not in c["label"].lower(), (
            f"cluster label {c['label']!r} becomes a self-assessment domain")
        assert c["label"] == "release planning", (
            "the representative must be the most-grounded NON-bookkeeping member")
        for gid in goal_ids:
            assert gid in c["node_ids"], (
                "a goal-shaped node was dropped from membership; that changes the "
                "cluster's accuracy and can invert the assessment")
        assert c["size"] == len(ids)
    finally:
        await conn.close()


async def test_a_cluster_that_is_entirely_bookkeeping_has_no_domain():
    """No non-bookkeeping member means there is nothing to assess.

    This is the original defect: a cluster of `failure of Goal #N` nodes, one per
    goal id, whose label became a domain and minted a capability AND a coverage
    row for every goal.
    """
    pytest.importorskip("scipy")
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        one = str([1.0] + [0.0] * 383)
        ids = []
        for gid in (102, 334, 515, 37):
            ids.append(await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness)
                   VALUES ($1, 'event', $2, $3::vector, 9) RETURNING id""",
                f"failure of Goal #{gid}", f"failure of goal #{gid}", one))
        assert await SM.cluster_concept_nodes(_Pool(conn), ids) == [], (
            "an all-bookkeeping cluster has no domain and must not be returned")
    finally:
        await conn.close()


async def test_the_over_ceiling_branch_applies_the_same_rules():
    """The branch a small graph never reaches.

    Review finding: changing ONLY the over-ceiling query's parameter index still
    satisfied every source scan, because no execution test entered that branch.
    `CLUSTER_HARD_CEILING` is module-level precisely so this test can lower it.
    """
    pytest.importorskip("scipy")
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    original = SM.CLUSTER_HARD_CEILING
    try:
        await _fresh(conn)
        one = str([1.0] + [0.0] * 383)
        ids = []
        for label, ntype, grounded in [
            ("release planning", "concept", 9), ("sprint scope", "concept", 8),
            ("roadmap", "concept", 7), ("failure of Goal #7", "event", 20),
            # A self node: these ARE excluded from membership, and that exclusion
            # lives in the branch under test.
            ("I have sparse coverage of x", "self_coverage", 30),
        ]:
            ids.append(await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness)
                   VALUES ($1, $2, lower($1), $3::vector, $4) RETURNING id""",
                label, ntype, one, grounded))
        SM.CLUSTER_HARD_CEILING = 4          # below len(ids), so the LIMIT branch runs
        clusters = await SM.cluster_concept_nodes(_Pool(conn), ids)
        assert clusters, "the over-ceiling branch returned nothing to assert on"
        c = clusters[0]
        assert "goal #" not in c["label"].lower(), (
            f"over-ceiling branch leaked {c['label']!r} as a cluster label")
        assert ids[4] not in c["node_ids"], (
            "the over-ceiling branch did not exclude self-model nodes")
    finally:
        SM.CLUSTER_HARD_CEILING = original
        await conn.close()


async def test_the_metric_reports_what_can_still_go_wrong():
    """The duplication ratio is gone, and this pins why.

    I replaced the stem heuristic with COUNT(DISTINCT normalized_label) and called
    it exact. It is vacuous: the partial unique index already guarantees live keys
    are distinct, so the ratio is 1.0 whatever is wrong. What the key CANNOT
    prevent is a legacy row and a contradiction, so those are what is reported.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)

        async def add(label, ntype, key):
            await conn.execute(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness)
                   VALUES ($1, $2, $3, $4::vector, 1)""", label, ntype, key, vec)

        # A contradiction: one question, two live answers, differing only by
        # node_type — which the unique index cannot stop.
        key = SM.self_identity("prediction_skill", "entity", SM.SCOPE_TYPE)
        await add("I'm good at predicting entity outcomes", "self_capability", key)
        await add("I struggle with entity predictions", "self_limitation", key)
        # A legacy row the back-fill could not identify.
        await add("I have very few nodes about event", "self_observation",
                  "i have very few nodes about event")

        intro = (await SM.collect_stats(_Pool(conn)))["introspection"]
        assert "unavailable" not in intro, intro
        assert "duplication" not in intro, (
            "the duplication ratio is vacuous under a unique index and must not "
            "come back — it would read 1.0 on exactly this graph")
        assert intro["contradictions"] == 1, (
            f"the agent holds both halves of a contradiction: {intro}")
        assert intro["legacy"] == 1, intro

        # Retiring one half clears the contradiction.
        await conn.execute(
            "UPDATE symbol_nodes SET archived = TRUE "
            "WHERE node_type = 'self_capability'")
        intro2 = (await SM.collect_stats(_Pool(conn)))["introspection"]
        assert intro2["contradictions"] == 0
    finally:
        await conn.close()


async def test_retention_never_archives_a_self_observation_by_label_shape():
    """Two sweeps were written here and both were removed. This pins WHY.

    The guard has to answer "are these two rows the same observation?" and there
    are only two ways to answer it. From the LABEL: unsound, because the domain is
    an unconstrained interpolation — prefix matching archived a different domain,
    a chain of anchored strips cascaded into domain text, and full-template
    matching still cannot separate a legacy `…about thing` + "(3 total)" from a
    CURRENT row whose domain is literally `thing (3 total)`. From STRUCTURED
    identity: impossible for these rows, because the pre-fix writer persisted only
    tier and trigger. The information was never written.

    The rows below are exactly the ambiguous cases. Retention must leave every one
    of them alone.
    """
    from nmem_sym import dreamstate as DS

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)

        async def add(label, ntype, grounded):
            return await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness, source_ids)
                   VALUES ($1, $2, lower($1), $3::vector, $4,
                           '[{"tier": "self_model", "trigger": "cycle"}]'::jsonb)
                   RETURNING id""",
                label, ntype, vec, grounded)

        rows = {
            # A genuine CURRENT row whose domain merely looks like a metric.
            "current_metric_domain": await add(
                "I have very few nodes about thing (3 total)", "self_observation", 2),
            # The plain-domain row that would have been treated as its replacement.
            "plain": await add(
                "I have very few nodes about thing", "self_observation", 9),
            # The prefix counterexample from round 1.
            "other_domain": await add(
                "I have very few nodes about event_sequence (3 total)",
                "self_observation", 3),
            "prefix_of_it": await add(
                "I have very few nodes about event", "self_observation", 9),
            # A real legacy row WITH a grounded replacement present. Even this one
            # must survive: it is indistinguishable from the first case.
            "legacy_trend": await add(
                "My accuracy on entity is improving (+23% over last 4 cycles)",
                "self_trend", 2),
            "trend_replacement": await add(
                "My accuracy on entity is improving", "self_trend", 9),
        }

        counts = await DS.run_retention(_Pool(conn))
        assert "self_legacy_labels" not in counts, (
            "the label-shaped sweep is back; it cannot tell a legacy metric from a "
            "domain that merely contains one")
        for name, nid in rows.items():
            assert await conn.fetchval(
                "SELECT archived FROM symbol_nodes WHERE id = $1", nid) is False, (
                f"retention archived {name!r} on a label-shape signal")
    finally:
        await conn.close()


async def test_a_genuine_external_goal_assessment_is_never_archived():
    """The sweep that used to live here was removed; this pins WHY.

    It archived assessments whose `source_ids` domain matched the goal pattern.
    Review found that `domain` is only the representative CLUSTER LABEL: a genuine
    external project goal extracted as "Goal #7" gets exactly that domain through
    the legitimate cluster path, so a real assessment would be archived with no
    replacement. Under-excluding from CLUSTERING is safe; ARCHIVING on the same
    ambiguous signal is not.
    """
    from nmem_sym import dreamstate as DS

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)

        async def add(label, ntype, source_ids):
            return await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness, source_ids)
                   VALUES ($1, $2, lower($1), $3::vector, 4, $4::jsonb) RETURNING id""",
                label, ntype, vec, source_ids)

        external = await add(
            "I'm good at predicting Goal #7 outcomes", "self_capability",
            '[{"domain": "Goal #7", "confidence": 0.9}]')
        internal = await add(
            "I'm good at predicting Goal #334 failure outcomes", "self_capability",
            '[{"domain": "Goal #334 failure", "confidence": 0.9}]')

        counts = await DS.run_retention(_Pool(conn))
        assert "self_goal_keyed_assessments" not in counts, (
            "the domain-matching sweep is back; it cannot distinguish an external "
            "project goal from the agent's own bookkeeping")
        for nid, what in ((external, "external project goal"),
                          (internal, "goal-keyed row")):
            assert await conn.fetchval(
                "SELECT archived FROM symbol_nodes WHERE id = $1", nid) is False, (
                f"retention archived a {what} on an ambiguous label signal")
    finally:
        await conn.close()



async def test_reextraction_preserves_ltd_weight_and_is_idempotent_per_source():
    """T064: re-extracting an edge must NOT restore its plasticity-owned weight, and must not
    manufacture groundedness for a source it already credited.

    The old `weight = GREATEST(symbol_edges.weight, confidence)` meant merely re-reading a memory
    lifted an LTD-weakened edge back to its extraction confidence — erasing what negative outcomes
    had learned. And `groundedness + 1` / unconditional source append double-counted a re-read of
    the same source. Extraction establishes an edge; plasticity owns its weight thereafter."""
    import json
    from nmem_sym import graph as G, plasticity as P, config

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        a, b = await node("metformin"), await node("glucose")

        eid = await G.upsert_edge(conn, a, b, "causes", 0.8, source_ltm_id=100)
        w0, g0 = await conn.fetchrow(
            "SELECT weight, groundedness FROM symbol_edges WHERE id=$1", eid)
        assert w0 == pytest.approx(0.8) and g0 == 1

        # A negative outcome weakens the edge (LTD): weight = GREATEST(0.8 - 0.5*0.3, floor) = 0.65.
        await P.apply_ltd(conn, [eid], strength=0.5, emit=False)
        w_ltd = await conn.fetchval("SELECT weight FROM symbol_edges WHERE id=$1", eid)
        assert w_ltd == pytest.approx(0.65)
        assert w_ltd > config.LTD_WEIGHT_FLOOR

        # Re-extract the SAME edge from a NEW source with HIGHER confidence. Pre-fix this restored
        # weight to 0.9; now weight stays LTD-weakened, corroboration lands on confidence+groundedness.
        await G.upsert_edge(conn, a, b, "causes", 0.9, source_ltm_id=200)
        w1, c1, g1, srcs1 = await conn.fetchrow(
            "SELECT weight, confidence, groundedness, source_ids FROM symbol_edges WHERE id=$1", eid)
        assert w1 == pytest.approx(0.65), "re-extraction erased LTD-learned weakness"
        assert c1 == pytest.approx(0.9), "confidence should take the corroborating max"
        assert g1 == 2, "a genuinely new source must ground the edge"
        assert {s["id"] for s in json.loads(srcs1)} == {100, 200}

        # Re-extract from the SAME source again — idempotent: no groundedness bump, no dup source.
        await G.upsert_edge(conn, a, b, "causes", 0.9, source_ltm_id=200)
        w2, g2, srcs2 = await conn.fetchrow(
            "SELECT weight, groundedness, source_ids FROM symbol_edges WHERE id=$1", eid)
        assert g2 == 2, "re-extracting an already-credited source manufactured groundedness"
        assert {s["id"] for s in json.loads(srcs2)} == {100, 200}
        assert w2 == pytest.approx(0.65)
    finally:
        await conn.close()


async def test_unfalsified_hypotheses_are_reaped_by_retention():
    """T063: activating the D4 give-up terminal state means hypotheses now enter
    `status='unfalsified'` live. Retention must reap them (they rode NO prune bucket
    before), on the superseded/disputed TTL — a terminal non-grounded outcome. A
    fresh unfalsified row inside the TTL survives; a grounded row of the same age is
    untouched (it has its own, longer TTL)."""
    from nmem_sym import dreamstate as DS, config

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        ttl = int(config.settings.retention_superseded_ttl_days)

        async def add(hid, status, age_days):
            await conn.execute(
                "INSERT INTO symbol_hypotheses (id,description,path_nodes,hypothesis_type,"
                "surprise_level,status,created_at) VALUES "
                "($1,$2,'[1,2]'::jsonb,'path_bridge','moderate',$3,"
                " NOW() - make_interval(days => $4))",
                hid, f"h{hid}", status, age_days)

        await add(1, "unfalsified", ttl + 5)   # old give-up → must be reaped
        await add(2, "unfalsified", 0)          # fresh give-up → must survive the TTL
        await add(3, "grounded", ttl + 5)       # old but grounded → longer TTL, survives

        counts = await DS.run_retention(_Pool(conn))

        assert counts.get("hyp_superseded", 0) >= 1, "the unfalsified bucket deleted nothing"
        alive = set(await conn.fetch("SELECT id FROM symbol_hypotheses"))
        alive_ids = {r["id"] for r in alive}
        assert 1 not in alive_ids, "an old unfalsified hypothesis was not reaped → unbounded growth"
        assert 2 in alive_ids, "a fresh unfalsified hypothesis was reaped inside its TTL"
        assert 3 in alive_ids, "a grounded hypothesis was reaped on the shorter superseded TTL"
    finally:
        await conn.close()

async def test_confirm_analogy_is_idempotent_and_guards_status():
    """T068: confirm_analogy promotes candidate->confirmed exactly once and never resurrects a
    rejected analogy."""
    from nmem_sym.analogy import confirm_analogy

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        # _fresh clears nodes/edges/hypotheses but NOT schemas/analogies/ledger.
        await conn.execute("DELETE FROM symbol_analogies; DELETE FROM symbol_schemas")
        sid = await conn.fetchval(
            "INSERT INTO symbol_schemas (name, edge_pattern, pattern_length) "
            "VALUES ('t068a', '[\"t068a\"]'::jsonb, 1) RETURNING id")

        async def analogy(status):
            return await conn.fetchval(
                "INSERT INTO symbol_analogies (schema_id, source_nodes, target_nodes, status) "
                "VALUES ($1, '[1,2]'::jsonb, '[3,4]'::jsonb, $2) RETURNING id", sid, status)

        cand = await analogy("candidate")
        rej = await analogy("rejected")

        assert await confirm_analogy(conn, cand) is True          # real transition
        row = await conn.fetchrow(
            "SELECT status, confirmed_at FROM symbol_analogies WHERE id=$1", cand)
        assert row["status"] == "confirmed" and row["confirmed_at"] is not None
        assert await confirm_analogy(conn, cand) is False         # idempotent: already confirmed
        assert await confirm_analogy(conn, rej) is False          # never resurrects a rejected one
        assert await conn.fetchval(
            "SELECT status FROM symbol_analogies WHERE id=$1", rej) == "rejected"
    finally:
        await conn.close()


async def test_analogy_echo_confirms_only_used_on_positive_turn():
    """T068: the echo pass confirms exactly the surfaced analogies the answer referenced, and only
    on a positively-graded turn; a non-positive turn's row is never even selected."""
    import json
    from unittest.mock import AsyncMock, patch
    from nmem_sym import surfacing_echo as SE

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        # _fresh clears nodes/edges/hypotheses but NOT schemas/analogies/ledger.
        await conn.execute(
            "DELETE FROM symbol_analogies; DELETE FROM symbol_schemas; "
            "DELETE FROM symbol_surfacing_ledger")
        vec = str([0.0] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        n1, n2, n3, n4 = [await node(x) for x in ("a", "b", "c", "d")]
        sid = await conn.fetchval(
            "INSERT INTO symbol_schemas (name, edge_pattern, pattern_length) "
            "VALUES ('t068b', '[\"t068b\"]'::jsonb, 1) RETURNING id")

        async def analogy(src, tgt):
            return await conn.fetchval(
                "INSERT INTO symbol_analogies (schema_id, source_nodes, target_nodes, status) "
                "VALUES ($1, $2::jsonb, $3::jsonb, 'candidate') RETURNING id",
                sid, json.dumps(src), json.dumps(tgt))

        a_used = await analogy([n1], [n2])
        a_unused = await analogy([n3], [n4])

        async def ledger(turn, outcome, analogy_ids):
            await conn.execute(
                "INSERT INTO symbol_surfacing_ledger "
                "(turn_id, agent_id, surface_kind, analogy_ids, outcome, produced_answer) "
                "VALUES ($1,'michelle','analogy',$2::jsonb,$3,'the produced answer')",
                turn, json.dumps(analogy_ids), outcome)

        await ledger("pos", 1.0, [a_used, a_unused])   # positive → eligible
        await ledger("neg", -1.0, [a_used])            # negative → must be ignored

        # The LLM says the answer relied only on a_used.
        with patch.object(SE, "_attribute_analogies_one", AsyncMock(return_value=[a_used])):
            stats = await SE.attribute_and_confirm_analogies(
                conn, vllm_backends=["http://x"], vllm_model="m")

        assert stats["confirmed"] == 1
        assert await conn.fetchval(
            "SELECT status FROM symbol_analogies WHERE id=$1", a_used) == "confirmed"
        assert await conn.fetchval(
            "SELECT status FROM symbol_analogies WHERE id=$1", a_unused) == "candidate"
        # Positive row stamped done with the used subset; negative row untouched (never selected).
        pos = await conn.fetchrow(
            "SELECT used_ids, attributed_at FROM symbol_surfacing_ledger WHERE turn_id='pos'")
        assert pos["attributed_at"] is not None
        assert {int(x) for x in json.loads(pos["used_ids"])} == {a_used}
        neg = await conn.fetchrow(
            "SELECT attributed_at FROM symbol_surfacing_ledger WHERE turn_id='neg'")
        assert neg["attributed_at"] is None
    finally:
        await conn.close()

async def test_credit_surfacing_ignores_analogy_row_used_ids():
    """T068 regression: credit_surfacing must NOT read an 'analogy' row's used_ids (analogy ids,
    a different id space) as hypothesis ids — doing so would resolve an unrelated hypothesis's
    path_edges and mis-credit them. Analogy rows carry no creditable edges → no-op, but the row is
    still stamped credited (lifecycle intact)."""
    import json
    from nmem_sym.plasticity import credit_surfacing

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_surfacing_ledger")
        vec = str([0.0] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        a, b = await node("a"), await node("b")
        eid = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness) VALUES ($1,$2,'causes',0.5,0.5,1) RETURNING id", a, b)
        # A hypothesis carrying that edge; its id is what an analogy id could collide with.
        hid = await conn.fetchval(
            "INSERT INTO symbol_hypotheses (description, path_nodes, path_edges, hypothesis_type, "
            "surprise_level, status) VALUES ('h','[1,2]'::jsonb,$1::jsonb,'path_bridge',"
            "'moderate','speculative') RETURNING id", json.dumps([eid]))
        # An 'analogy' ledger row whose used_ids holds an analogy id equal to the hypothesis id
        # (exactly what attribute_and_confirm_analogies stamps), positive outcome, uncredited.
        await conn.execute(
            "INSERT INTO symbol_surfacing_ledger (turn_id, agent_id, surface_kind, analogy_ids, "
            "used_ids, hypothesis_ids, edge_ids, outcome, produced_answer, attributed_at) "
            "VALUES ('t','m','analogy',$1::jsonb,$1::jsonb,'[]'::jsonb,'[]'::jsonb,1.0,'ans',NOW())",
            json.dumps([hid]))

        w0 = await conn.fetchval("SELECT weight FROM symbol_edges WHERE id=$1", eid)
        await credit_surfacing(_Pool(conn))
        w1 = await conn.fetchval("SELECT weight FROM symbol_edges WHERE id=$1", eid)
        assert w1 == pytest.approx(w0), \
            "credit_surfacing mis-credited a hypothesis edge from an analogy row's used_ids"
        assert await conn.fetchval(
            "SELECT credited_at FROM symbol_surfacing_ledger WHERE turn_id='t'") is not None
    finally:
        await conn.close()


# ── Structural-identity back-fill ───────────────────────────────────────────

async def test_backfill_merges_the_rows_that_were_always_one_assessment():
    """The cutover step. Merging is the point, not a side effect.

    Live on Michelle: one canonical `self_limitation` at groundedness 11 beside
    ELEVEN orphans stuck at 1, because the enrichment rewrote the label and so the
    key. All twelve are the same assessment — a claim that could not be made from
    prose in three review rounds, and is trivially true once the key is
    (kind, subject). Groundedness is SUMMED because each orphan was a
    re-observation that should have incremented the survivor.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)
        src_ids = '[{"tier": "self_model", "domain": "concept", "confidence": 0.8}]'

        canonical = await conn.fetchval(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness, source_ids)
               VALUES ('I struggle with concept predictions', 'self_limitation',
                       'i struggle with concept predictions', $1::vector, 11,
                       $2::jsonb) RETURNING id""", vec, src_ids)
        orphans = []
        for i in range(11):
            orphans.append(await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness, source_ids)
                   VALUES ($1, 'self_limitation', $2, $3::vector, 1, $4::jsonb)
                   RETURNING id""",
                f"I struggle with concept predictions BECAUSE: avg LTP 0.{i}",
                f"i struggle with concept predictions because: avg ltp 0.{i}",
                vec, src_ids))

        dry = await SM.backfill_structural_identity(_Pool(conn), dry_run=True)
        assert dry["merged"] == 11 and dry["rekeyed"] == 1, dry
        assert await conn.fetchval(
            "SELECT count(*) FROM symbol_nodes WHERE archived") == 0, (
            "a dry run must not write")

        got = await SM.backfill_structural_identity(_Pool(conn))
        assert got["merged"] == 11 and got["rekeyed"] == 1, got

        row = await conn.fetchrow(
            "SELECT normalized_label, groundedness, archived, label "
            "FROM symbol_nodes WHERE id = $1", canonical)
        assert row["normalized_label"] == SM.self_identity("prediction_skill", "concept", SM.SCOPE_TYPE)
        assert row["archived"] is False
        assert row["groundedness"] == 11 + 11, (
            "each orphan was a re-observation and must be folded back in")
        # The survivor carries the NEWEST answer, not the most-grounded row's.
        # Here every member says the same thing, so any of their labels is
        # correct, and the next cycle re-renders it anyway.
        assert "I struggle with concept predictions" in row["label"]
        for oid in orphans:
            assert await conn.fetchval(
                "SELECT archived FROM symbol_nodes WHERE id = $1", oid) is True
            assert await conn.fetchval(
                "SELECT count(*) FROM symbol_nodes WHERE id = $1", oid) == 1, (
                "ARCHIVE, never delete — these rows are the observation history")

        # Idempotent: a second run has nothing to do.
        again = await SM.backfill_structural_identity(_Pool(conn))
        assert again["merged"] == 0 and again["rekeyed"] == 0, again
    finally:
        await conn.close()


async def test_backfill_leaves_what_it_cannot_identify():
    """And that is what finally makes the cleanup sound.

    A pre-fix `self_observation` persisted only tier and trigger — no domain — so
    its subject is unrecoverable. It keeps its prose key, which makes it
    IDENTIFIABLE as pre-refactor. Three review rounds could not build that test
    from the label; it falls out of the refactor for free.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)
        unknowable = await conn.fetchval(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness, source_ids)
               VALUES ('I have very few nodes about event', 'self_observation',
                       'i have very few nodes about event', $1::vector, 4,
                       '[{"tier": "self_model", "trigger": "coverage_gap"}]'::jsonb)
               RETURNING id""", vec)
        # Same producer, but written by the CURRENT code, so the domain is there.
        knowable = await conn.fetchval(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness, source_ids, metadata)
               VALUES ('I have very few nodes about entity', 'self_observation',
                       'i have very few nodes about entity', $1::vector, 2,
                       '[{"tier": "self_model"}]'::jsonb,
                       '{"trigger": "coverage_gap",
                         "evidence": {"domain": "entity", "count": 3}}'::jsonb)
               RETURNING id""", vec)

        got = await SM.backfill_structural_identity(_Pool(conn))
        assert got["unidentifiable"] == 1, got
        assert got["rekeyed"] == 1, got

        assert await conn.fetchval(
            "SELECT normalized_label FROM symbol_nodes WHERE id = $1", knowable
        ) == SM.self_identity("node_count", "entity", SM.SCOPE_TYPE)
        assert await conn.fetchval(
            "SELECT normalized_label FROM symbol_nodes WHERE id = $1", unknowable
        ) == "i have very few nodes about event", "an unknowable row must be left alone"
        assert await conn.fetchval(
            "SELECT archived FROM symbol_nodes WHERE id = $1", unknowable) is False
        assert SM.is_self_identity("i have very few nodes about event") is False, (
            "and it must be identifiable as pre-refactor")
    finally:
        await conn.close()


async def test_the_writer_matches_what_the_backfill_wrote():
    """The property the whole cutover rests on.

    If the back-filled key and the key the writer computes differ by so much as
    normalization, the first cycle mints a duplicate of every assessment and the
    back-fill was worse than useless. This is why the back-fill is Python calling
    `self_identity()` rather than SQL re-implementing `normalize_label` — which
    does camelCase splitting, and would have been reproduced by hand.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)
        # A domain that exercises normalization: camelCase and a separator.
        await conn.execute(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness, source_ids)
               VALUES ('I have sparse coverage of DriveEngine', 'self_coverage',
                       'i have sparse coverage of driveengine', $1::vector, 5,
                       '[{"tier":"self_model","domain":"DriveEngine"}]'::jsonb)""",
            vec)
        await SM.backfill_structural_identity(_Pool(conn))
        backfilled = await conn.fetchval(
            "SELECT normalized_label FROM symbol_nodes WHERE NOT archived "
            "AND node_type = 'self_coverage'")

        # What the WRITER would compute for the same assessment.
        writer = SM.SelfAssessment(
            label="I have dense knowledge about DriveEngine",
            node_type='self_coverage', domain='DriveEngine',
            confidence=0.5, kind='coverage', scope=SM.SCOPE_CLUSTER).identity()
        assert backfilled == writer, (
            f"back-fill wrote {backfilled!r} but the writer computes {writer!r}; "
            f"the first cycle would duplicate every assessment")
    finally:
        await conn.close()


async def test_evidence_changes_no_longer_mint_a_row():
    """The whole refactor, stated as one behaviour.

    Run the same producer twice with DIFFERENT evidence. Before the refactor this
    minted two rows, because the metric was in the label and the label was the
    key. Now it must deepen one row and re-render its prose.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)

        class _Embedder:
            def embed(self, text):
                return [0.0] * 384

        pool, emb = _Pool(conn), _Embedder()

        async def cycle(accuracy):
            stats = {'domain_accuracy': {'concept': {'accuracy': accuracy,
                                                     'total': 20}}}
            await SM.record_observations(pool, stats, emb, None)

        await cycle(0.10)          # "often wrong"
        await cycle(0.05)          # still wrong, different accuracy
        rows = await conn.fetch(
            "SELECT label, normalized_label, groundedness FROM symbol_nodes "
            "WHERE node_type = 'self_observation' AND NOT archived")
        assert len(rows) == 1, (
            f"two evidence values minted {len(rows)} rows: {[r['label'] for r in rows]}")
        assert rows[0]["groundedness"] == 2, "the second cycle must DEEPEN the row"
        assert rows[0]["normalized_label"] == SM.self_identity(
            'prediction_accuracy', 'concept', SM.SCOPE_TYPE)

        # And the ANSWER flipping must update the same row, not mint a rival.
        await cycle(0.95)          # now "reliable"
        rows = await conn.fetch(
            "SELECT label, groundedness FROM symbol_nodes "
            "WHERE node_type = 'self_observation' AND NOT archived")
        assert len(rows) == 1, (
            "flipping the answer minted a rival row; the kind must be the "
            "QUESTION, so that a change of answer is an update")
        assert "reliable" in rows[0]["label"], (
            "the label is a rendering of current evidence and must be refreshed")
        assert rows[0]["groundedness"] == 3
    finally:
        await conn.close()


async def test_an_observation_without_a_kind_is_refused_not_mis_keyed():
    """A new producer that starts persisting must fail loudly, not silently.

    Without the guard it would key on '' and collide with every other kindless
    row — a fragmentation bug of a new shape, introduced by the fix for the old
    one.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)

        class _Embedder:
            def embed(self, text):
                return [0.0] * 384

        # Drive the identity boundary directly with one kindless observation and
        # one that declares a kind, so the test proves the guard discriminates
        # rather than that nothing was written.
        obs = [
            SM.SelfObservation(label="Something I noticed", trigger='novel'),
            SM.SelfObservation(label="I have very few nodes about entity",
                               kind='node_count', subject='entity',
                               scope=SM.SCOPE_TYPE,
                               trigger='coverage_gap',
                               data={'domain': 'entity', 'count': 3}),
        ]
        written = await SM.persist_observations(_Pool(conn), obs, _Embedder())
        assert written == 1, f"expected exactly the kinded observation, got {written}"
        rows = await conn.fetch(
            "SELECT label, normalized_label FROM symbol_nodes "
            "WHERE node_type = 'self_observation'")
        assert len(rows) == 1
        assert rows[0]["label"] == "I have very few nodes about entity"
        assert rows[0]["normalized_label"] == SM.self_identity('node_count', 'entity', SM.SCOPE_TYPE)
    finally:
        await conn.close()


async def test_a_flipped_verdict_retires_its_opposite():
    """The agent must not assert both halves of a contradiction about itself.

    `self_capability` and `self_limitation` are two ANSWERS to one question and
    share a key (`self:prediction_skill:<subject>`), differing only by node_type —
    so the upsert cannot reconcile them. Before this, a domain going good→bad left
    BOTH rows live, and both reach the agent's own prompt and seed its hypotheses.

    Pre-dates the identity refactor; the refactor is what made it visible, because
    "these answer the same question" is now something the data states rather than
    something a string comparison guesses.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)

        class _Embedder:
            def embed(self, text):
                return [0.0] * 384

        pool, emb = _Pool(conn), _Embedder()

        async def cycle(accuracy):
            await SM.derive_assessments(
                pool, {'domain_accuracy': {'entity': {'accuracy': accuracy,
                                                      'total': 30}}}, emb)

        await cycle(0.95)                       # good -> capability
        live = await conn.fetch(
            "SELECT node_type FROM symbol_nodes WHERE NOT archived "
            "AND node_type IN ('self_capability','self_limitation')")
        assert [r["node_type"] for r in live] == ["self_capability"]

        await cycle(0.05)                       # bad -> limitation
        live = await conn.fetch(
            "SELECT node_type, label FROM symbol_nodes WHERE NOT archived "
            "AND node_type IN ('self_capability','self_limitation')")
        assert len(live) == 1, (
            "the agent is asserting both halves of a contradiction about itself: "
            f"{[r['label'] for r in live]}")
        assert live[0]["node_type"] == "self_limitation"

        # ARCHIVED, not deleted — the superseded belief is still queryable.
        gone = await conn.fetchrow(
            "SELECT archived FROM symbol_nodes WHERE node_type = 'self_capability'")
        assert gone is not None and gone["archived"] is True

        # And flipping back retires the limitation in turn.
        await cycle(0.95)
        live = await conn.fetch(
            "SELECT node_type FROM symbol_nodes WHERE NOT archived "
            "AND node_type IN ('self_capability','self_limitation')")
        assert [r["node_type"] for r in live] == ["self_capability"], (
            "reconciliation must work in both directions")

        # ── Both paths disagreeing in ONE cycle ──
        #
        # The node_type path and the cluster path can both emit for the same
        # subject. Without excluding rows written by this cycle they archive each
        # other and the agent is left asserting NOTHING about the domain — worse
        # than the contradiction, and silent.
        await _fresh(conn)
        await SM.derive_assessments(pool, {
            'domain_accuracy': {'entity': {'accuracy': 0.95, 'total': 30}},
            'concept_clusters': [{
                'label': 'entity', 'accuracy': 0.05, 'total': 30, 'size': 8,
                'node_ids': [], 'avg_groundedness': 3.0, 'central_node_id': None,
            }],
        }, emb)
        live = await conn.fetch(
            "SELECT node_type, label FROM symbol_nodes WHERE NOT archived "
            "AND node_type IN ('self_capability','self_limitation')")
        assert live, (
            "one cycle emitted both verdicts for 'entity' and they archived each "
            "other — the agent now asserts nothing about the domain at all")
    finally:
        await conn.close()


async def test_backfill_does_not_resurrect_an_obsolete_answer():
    """The survivor is the most GROUNDED row; the answer is the most RECENT one.

    Review finding: an old "improving" row at groundedness 20 beat a new
    "degrading" row at 2, and the survivor kept the stale label, metadata and
    embedding while gaining a fresh `updated_at` — so an obsolete belief came back
    looking current, and a later cycle need not repair it because trend detection
    can emit nothing. Groundedness counts how often a question was asked. It is
    not evidence that an answer is still true.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)
        src = '[{"tier": "self_model", "domain": "entity"}]'

        old_id = await conn.fetchval(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness, source_ids, metadata, updated_at)
               VALUES ('My accuracy on entity is improving', 'self_trend',
                       'my accuracy on entity is improving', $1::vector, 20,
                       $2::jsonb, '{"direction": "improving"}'::jsonb,
                       NOW() - INTERVAL '30 days') RETURNING id""", vec, src)
        await conn.execute(
            """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                   embedding, groundedness, source_ids, metadata, updated_at)
               VALUES ('My accuracy on entity is degrading', 'self_trend',
                       'my accuracy on entity is degrading', $1::vector, 2,
                       $2::jsonb, '{"direction": "degrading"}'::jsonb,
                       NOW()) """, vec, src)

        await SM.backfill_structural_identity(_Pool(conn))

        live = await conn.fetch(
            "SELECT id, label, metadata, groundedness FROM symbol_nodes "
            "WHERE node_type = 'self_trend' AND NOT archived")
        assert len(live) == 1, f"expected one surviving trend, got {len(live)}"
        row = live[0]
        assert row["id"] == old_id, (
            "the most-grounded row should survive, to keep its id and history")
        assert row["groundedness"] == 22, "observation counts are folded in"
        assert "degrading" in row["label"], (
            "the survivor resurrected the obsolete answer: groundedness counts "
            "how often the question was asked, not whether the answer holds")
        meta = row["metadata"]
        if isinstance(meta, str):
            import json as _j
            meta = _j.loads(meta)
        assert meta.get("direction") == "degrading", (
            "the metadata must move with the answer, not stay with the id")
    finally:
        await conn.close()


async def test_backfill_merge_is_atomic():
    """A crash between archiving and re-keying must not lose the history.

    Review reproduced it: the two statements were unprotected, so a crash between
    them permanently excluded the losers from later runs and their groundedness
    never reached the survivor (5 + 3 stayed 5). Here the re-key is forced to fail
    and the archive must roll back with it.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)
        src = '[{"tier": "self_model", "domain": "entity"}]'
        ids = []
        for label, g in [("I struggle with entity predictions", 5),
                         ("I struggle with entity predictions BECAUSE: x", 3)]:
            ids.append(await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness, source_ids)
                   VALUES ($1, 'self_limitation', lower($1), $2::vector, $3,
                           $4::jsonb) RETURNING id""", label, vec, g, src))

        class _Exploding(_Pool):
            """Fails the re-key, exactly where a crash would land."""

            def acquire(self):
                real = self._c

                class _C:
                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, *exc):
                        return False

                    def transaction(self):
                        return real.transaction()

                    async def execute(self, sql, *a):
                        if "normalized_label = $2" in sql:
                            raise RuntimeError("simulated crash")
                        return await real.execute(sql, *a)

                return _C()

        with pytest.raises(RuntimeError):
            await SM.backfill_structural_identity(_Exploding(conn))

        rows = await conn.fetch(
            "SELECT id, archived, groundedness FROM symbol_nodes ORDER BY id")
        assert all(not r["archived"] for r in rows), (
            "the archive was committed without the re-key; those rows are now "
            "invisible to every later run and their history is lost")
        assert [r["groundedness"] for r in rows] == [5, 3], "no partial folding"

        # And a clean retry still completes.
        await SM.backfill_structural_identity(_Pool(conn))
        live = await conn.fetch(
            "SELECT groundedness FROM symbol_nodes WHERE NOT archived")
        assert [r["groundedness"] for r in live] == [8]
    finally:
        await conn.close()


async def test_a_changed_answer_changes_the_embedding():
    """The vector must not keep pointing at the opposite answer.

    Each writer computes a fresh embedding and used to discard it on conflict, so
    "often wrong" -> "reliable" updated the prose while the vector still encoded
    "often wrong" — and that vector drives recall and activation-based hypothesis
    seeding, not just display.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)

        class _Embedder:
            """Distinct vectors per text, so drift is observable."""

            def embed(self, text):
                v = [0.0] * 384
                v[hash(text) % 384] = 1.0
                return v

        pool, emb = _Pool(conn), _Embedder()

        async def cycle(accuracy):
            await SM.record_observations(
                pool, {'domain_accuracy': {'concept': {'accuracy': accuracy,
                                                       'total': 20}}}, emb, None)

        await cycle(0.05)                       # "often wrong"
        first = await conn.fetchval(
            "SELECT embedding::text FROM symbol_nodes "
            "WHERE node_type = 'self_observation'")
        await cycle(0.95)                       # "reliable"
        row = await conn.fetchrow(
            "SELECT label, embedding::text AS emb FROM symbol_nodes "
            "WHERE node_type = 'self_observation'")
        assert "reliable" in row["label"], "the prose must follow the evidence"
        assert row["emb"] != first, (
            "the embedding still encodes the opposite answer; it drives recall "
            "and activation-based seeding, so this is not cosmetic")
    finally:
        await conn.close()


# ── A1: falsifiability and temporal verdicts ────────────────────────────────

async def _hyp(conn, *, desc, predicate, status='speculative',
               confirming=0, refuting=0, horizon=None, valid_from=None):
    import json as _j
    return await conn.fetchval(
        """INSERT INTO symbol_hypotheses
               (description, path_nodes, path_edges, novelty_score, plausibility,
                confidence, status, test_predicate, evidence_confirming,
                evidence_refuting, horizon_at, valid_from)
           VALUES ($1,'[]'::jsonb,'[]'::jsonb,0.5,0.5,0.5,$2,$3::jsonb,$4,$5,$6,$7)
           RETURNING id""",
        desc, status, _j.dumps(predicate), confirming, refuting, horizon, valid_from)


async def test_silence_past_the_horizon_refutes_a_falsifiable_hypothesis():
    """95.2% of 482 live hypotheses sat in `speculative`, never revisited.

    They did not fail — nothing COULD make them fail, because a claim with no
    deadline is never wrong, only pending. This is the channel through which
    absence of evidence becomes evidence.
    """
    from datetime import datetime, timedelta, timezone
    from nmem_sym import hypothesis as H

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_hypotheses")
        past = datetime.now(timezone.utc) - timedelta(days=1)

        falsifiable = await _hyp(
            conn, desc="x causes y",
            predicate={"kind": "ltm_observation", "watch_for": "w",
                       "refute_when": "r", "falsifiable": True,
                       "temporal_scope": "persistent"},
            horizon=past)
        # No refuting observation was ever offered, so silence says nothing
        # about the claim — only about the test.
        unfalsifiable = await _hyp(
            conn, desc="vague claim",
            predicate={"kind": "ltm_observation", "watch_for": "w",
                       "falsifiable": False, "temporal_scope": "persistent"},
            horizon=past)
        # Partly borne out: under-evidenced, not refuted.
        partly = await _hyp(
            conn, desc="half seen",
            predicate={"kind": "ltm_observation", "watch_for": "w",
                       "refute_when": "r", "falsifiable": True,
                       "temporal_scope": "persistent"},
            horizon=past, confirming=1)
        not_due = await _hyp(
            conn, desc="still watching",
            predicate={"kind": "ltm_observation", "watch_for": "w",
                       "refute_when": "r", "falsifiable": True,
                       "temporal_scope": "persistent"},
            horizon=datetime.now(timezone.utc) + timedelta(days=7))

        out = await H.expire_hypotheses_past_horizon(_Pool(conn))
        assert out["expired"] == 1, out

        async def status(hid):
            return await conn.fetchval(
                "SELECT status FROM symbol_hypotheses WHERE id = $1", hid)

        assert await status(falsifiable) == "disputed"
        assert await status(unfalsifiable) == "speculative", (
            "silence refuted a hypothesis whose test could never have failed — "
            "that manufactures an error signal out of the generator's weakness")
        assert await status(partly) == "speculative", (
            "a partly-evidenced claim is under-evidenced, not refuted")
        assert await status(not_due) == "speculative"

        assert await conn.fetchval(
            "SELECT closure_reason FROM symbol_hypotheses WHERE id = $1",
            falsifiable) == "refuted_by_silence", (
            "a verdict from silence must be distinguishable from one from an "
            "observation — it is weaker evidence")
    finally:
        await conn.close()


async def test_circuit_breaker_neutralizes_held_edge_on_contradiction():
    """Michelle's circuit breaker: a HELD edge (myelinated / high-weight) with >= min_contradictions
    confident contradicting memories is NEUTRALISED for re-test — myelinated=FALSE, ltp/ltd=0,
    weight=confidence. A non-held edge is never swept; below-threshold contradictions don't trip it."""
    import json
    from unittest.mock import MagicMock, AsyncMock, patch
    from nmem_sym import plasticity as P, config

    conn = await asyncpg.connect(_DSN)
    old_min = config.settings.edge_circuit_breaker_min_contradictions
    try:
        await _fresh(conn)
        await conn.execute("ALTER TABLE nmem_long_term_memory ADD COLUMN IF NOT EXISTS embedding vector(384)")
        await conn.execute("DELETE FROM nmem_long_term_memory")
        config.settings.edge_circuit_breaker_min_contradictions = 2
        vec = str([0.1] * 384)
        emb = MagicMock(); emb.embed = MagicMock(return_value=[0.1] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        s, t = await node("metformin"), await node("hypoglycemia")
        held = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness, ltp_score, myelinated) VALUES ($1,$2,'causes',0.95,0.7,1,0.9,TRUE) RETURNING id", s, t)
        s2, t2 = await node("aspirin"), await node("rash")
        weak = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness, myelinated) VALUES ($1,$2,'causes',0.4,0.4,1,FALSE) RETURNING id", s2, t2)
        for c in ("metformin does not cause hypoglycemia",
                  "no association between metformin and hypoglycemia was found"):
            await conn.execute(
                "INSERT INTO nmem_long_term_memory (content, embedding) VALUES ($1,$2::vector)", c, vec)

        async def judge_both(backends, model, relationship, candidates):
            return [c["id"] for c in candidates]                # both memories contradict

        with patch.object(P, "_judge_edge_contradictions", judge_both), \
             patch.object(P, "viz_emit", AsyncMock()):
            stats = await P.revalidate_held_edges(conn, emb, vllm_backends=["http://x"], vllm_model="m")

        assert stats["neutralized"] == 1, stats
        r = await conn.fetchrow(
            "SELECT myelinated, ltp_score, ltd_score, weight, confidence, last_reeval_at "
            "FROM symbol_edges WHERE id=$1", held)
        assert r["myelinated"] is False and r["ltp_score"] == 0.0 and r["ltd_score"] == 0.0
        assert r["weight"] == r["confidence"], "weight must reset to the extraction baseline"
        assert r["last_reeval_at"] is not None
        # The non-held edge is never swept.
        assert await conn.fetchval("SELECT last_reeval_at FROM symbol_edges WHERE id=$1", weak) is None

        # Below the min-contradiction bar → NOT neutralised, but rotation stamped.
        await conn.execute(
            "UPDATE symbol_edges SET myelinated=TRUE, ltp_score=0.9, weight=0.95, last_reeval_at=NULL "
            "WHERE id=$1", held)

        async def judge_one(backends, model, relationship, candidates):
            return [candidates[0]["id"]]                        # only one contradiction (< 2)

        with patch.object(P, "_judge_edge_contradictions", judge_one), \
             patch.object(P, "viz_emit", AsyncMock()):
            stats2 = await P.revalidate_held_edges(conn, emb, vllm_backends=["http://x"], vllm_model="m")
        assert stats2["neutralized"] == 0
        assert await conn.fetchval(
            "SELECT myelinated FROM symbol_edges WHERE id=$1", held) is True   # untouched
        assert await conn.fetchval(
            "SELECT last_reeval_at FROM symbol_edges WHERE id=$1", held) is not None  # rotation stamped
    finally:
        config.settings.edge_circuit_breaker_min_contradictions = old_min
        await conn.close()


async def test_edge_recovery_reopens_suppressed_edge_on_confirmation():
    """T120 (the recovery mirror, DEFAULT-OFF): a SUPPRESSED edge (high ltd_score / low weight) with
    >= min_confirmations confirming memories is RECOVERED to baseline (weight=confidence, ltp/ltd=0)
    so it re-earns. No-op when the flag is off; a HELD edge is never swept by recovery."""
    import json
    from unittest.mock import MagicMock, AsyncMock, patch
    from nmem_sym import plasticity as P, config

    conn = await asyncpg.connect(_DSN)
    old_enabled = config.settings.edge_recovery_enabled
    old_min = config.settings.edge_recovery_min_confirmations
    try:
        await _fresh(conn)
        await conn.execute("ALTER TABLE nmem_long_term_memory ADD COLUMN IF NOT EXISTS embedding vector(384)")
        # The recovery candidate fetch joins nmem_journal_entries (self-authored exclusion, a host
        # table present in prod where the hypothesis judge already uses this clause).
        await conn.execute("CREATE TABLE IF NOT EXISTS nmem_journal_entries "
                           "(id BIGSERIAL PRIMARY KEY, entry_type TEXT)")
        await conn.execute("DELETE FROM nmem_long_term_memory")
        config.settings.edge_recovery_min_confirmations = 2
        vec = str([0.2] * 384)
        emb = MagicMock(); emb.embed = MagicMock(return_value=[0.2] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        s, t = await node("aspirin"), await node("headache")
        # SUPPRESSED by a CONTRADICTION (recovery-eligible); a disuse/NULL edge is excluded (guard test below).
        sup = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness, ltd_score, myelinated, last_ltd_cause) "
            "VALUES ($1,$2,'treats',0.05,0.7,1,0.9,FALSE,'contradiction') RETURNING id", s, t)
        s2, t2 = await node("x"), await node("y")
        held = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness, myelinated) VALUES ($1,$2,'causes',0.95,0.9,1,TRUE) RETURNING id", s2, t2)
        # TWO DISTINCT confirming claims: vec (cos 1.0 to the query) and vec2 (~0.84 to the query — a
        # candidate at >0.5, but a SEPARATE cluster at the 0.9 dedup threshold). Two distinct claims meet
        # min_conf=2.
        vec2 = str([0.2] * 270 + [0.0] * 114)
        await conn.execute("INSERT INTO nmem_long_term_memory (content, embedding) VALUES ($1,$2::vector)",
                           "aspirin does treat headache", vec)
        await conn.execute("INSERT INTO nmem_long_term_memory (content, embedding) VALUES ($1,$2::vector)",
                           "aspirin is effective for headache relief", vec2)

        # DEFAULT-OFF → no-op.
        config.settings.edge_recovery_enabled = False
        assert (await P.revalidate_suppressed_edges(
            conn, emb, vllm_backends=["http://x"], vllm_model="m"))["recovered"] == 0

        # Armed + >= 2 confirmations → RECOVER to baseline.
        config.settings.edge_recovery_enabled = True

        async def confirm_both(backends, model, relationship, candidates, *, mode):
            assert mode == "confirms"
            return [c["id"] for c in candidates]

        with patch.object(P, "_judge_edge_relation", confirm_both), \
             patch.object(P, "viz_emit", AsyncMock()):
            stats = await P.revalidate_suppressed_edges(
                conn, emb, vllm_backends=["http://x"], vllm_model="m")

        assert stats["recovered"] == 1, stats
        r = await conn.fetchrow(
            "SELECT weight, confidence, ltd_score, ltp_score, last_reeval_at "
            "FROM symbol_edges WHERE id=$1", sup)
        assert r["weight"] == r["confidence"] and r["ltd_score"] == 0.0 and r["ltp_score"] == 0.0
        assert r["last_reeval_at"] is not None
        # A HELD edge (not suppressed) is never swept by recovery.
        assert await conn.fetchval("SELECT last_reeval_at FROM symbol_edges WHERE id=$1", held) is None
    finally:
        config.settings.edge_recovery_enabled = old_enabled
        config.settings.edge_recovery_min_confirmations = old_min
        await conn.close()


async def test_edge_recovery_skips_disuse_and_near_duplicate_confirmations():
    """T120 redesign guards: recovery must NOT re-open (a) an edge suppressed by DISUSE/NULL cause — only
    'contradiction'-suppressed edges are recovery-eligible; nor (b) a contradiction edge whose confirmations
    are NEAR-IDENTICAL restatements — after semantic-cluster dedup they are ONE claim, below min_conf ('the
    consensus of the exhausted', the exact misfire this redesign fixes)."""
    import json
    from unittest.mock import MagicMock, AsyncMock, patch
    from nmem_sym import plasticity as P, config

    conn = await asyncpg.connect(_DSN)
    old_enabled = config.settings.edge_recovery_enabled
    old_min = config.settings.edge_recovery_min_confirmations
    try:
        await _fresh(conn)
        await conn.execute("ALTER TABLE nmem_long_term_memory ADD COLUMN IF NOT EXISTS embedding vector(384)")
        await conn.execute("CREATE TABLE IF NOT EXISTS nmem_journal_entries "
                           "(id BIGSERIAL PRIMARY KEY, entry_type TEXT)")
        await conn.execute("DELETE FROM nmem_long_term_memory")
        config.settings.edge_recovery_enabled = True
        config.settings.edge_recovery_min_confirmations = 2
        vec = str([0.2] * 384)
        emb = MagicMock(); emb.embed = MagicMock(return_value=[0.2] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        # (a) suppressed by DISUSE — must be EXCLUDED from recovery even with plenty of confirmations.
        sd, td = await node("disuse_s"), await node("disuse_t")
        disuse = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness, ltd_score, myelinated, last_ltd_cause) "
            "VALUES ($1,$2,'treats',0.05,0.7,1,0.9,FALSE,'disuse') RETURNING id", sd, td)
        # (b) suppressed by CONTRADICTION, but confirmations are NEAR-IDENTICAL (same embedding) → 1 claim.
        sc, tc = await node("contra_s"), await node("contra_t")
        contra = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness, ltd_score, myelinated, last_ltd_cause) "
            "VALUES ($1,$2,'treats',0.05,0.7,1,0.9,FALSE,'contradiction') RETURNING id", sc, tc)
        # Four confirming rows, ALL with the identical embedding vec → one cluster → one distinct claim.
        for c in ("restated fact one", "restated fact two", "restated fact three", "restated fact four"):
            await conn.execute(
                "INSERT INTO nmem_long_term_memory (content, embedding) VALUES ($1,$2::vector)", c, vec)

        async def confirm_all(backends, model, relationship, candidates, *, mode):
            return [c["id"] for c in candidates]   # judge confirms every candidate

        with patch.object(P, "_judge_edge_relation", confirm_all), \
             patch.object(P, "viz_emit", AsyncMock()):
            stats = await P.revalidate_suppressed_edges(
                conn, emb, vllm_backends=["http://x"], vllm_model="m")

        # NEITHER edge recovers: disuse is gated out (never even judged); contradiction has only 1 distinct
        # claim after dedup (< min_conf=2).
        assert stats["recovered"] == 0, stats
        for eid in (disuse, contra):
            r = await conn.fetchrow("SELECT weight, ltd_score FROM symbol_edges WHERE id=$1", eid)
            assert r["weight"] == 0.05 and r["ltd_score"] == 0.9, (eid, dict(r))   # untouched
        # The disuse edge is never a candidate (cause gate), so it's not even rotation-stamped.
        assert await conn.fetchval(
            "SELECT last_reeval_at FROM symbol_edges WHERE id=$1", disuse) is None
    finally:
        config.settings.edge_recovery_enabled = old_enabled
        config.settings.edge_recovery_min_confirmations = old_min
        await conn.close()


async def test_apply_ltd_disuse_does_not_clobber_contradiction():
    """T120 (review Finding 2): last_ltd_cause is last-writer-wins, but a diffuse 'disuse' write (e.g. the
    per-cycle credit_surfacing negative-outcome weaken) must NOT downgrade a prior 'contradiction' — else a
    genuinely-falsified, recovery-eligible edge is silently barred from the re-entry path. Explicit causes
    still write."""
    from nmem_sym import plasticity as P

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label) "
                "VALUES ($1,'entity',lower($1)) RETURNING id", label)

        s, t = await node("p"), await node("q")
        e = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness) "
            "VALUES ($1,$2,'treats',0.5,0.5,1) RETURNING id", s, t)

        async def cause():
            return await conn.fetchval("SELECT last_ltd_cause FROM symbol_edges WHERE id=$1", e)

        await P.apply_ltd(conn, [e], cause="contradiction", emit=False)
        assert await cause() == "contradiction"
        # A diffuse disuse write (default) must NOT erase the contradiction record.
        await P.apply_ltd(conn, [e], emit=False)
        assert await cause() == "contradiction"
        # But an EXPLICIT cause still writes.
        await P.apply_ltd(conn, [e], cause="capability", emit=False)
        assert await cause() == "capability"
    finally:
        await conn.close()


async def test_edge_recovery_single_linkage_collapses_nontransitive_paraphrases():
    """T120 (review Finding 1): distinct-claim counting must be SINGLE-LINKAGE (transitive), not greedy
    rep-only. Three restatements of ONE fact with embeddings on an arc — cos(A,B)=cos(B,C)=0.95 but
    cos(A,C)=0.805 — are one claim. Greedy rep-only counting would call them 2 and (mis)recover; single-
    linkage collapses them to 1 (< min_conf=2 → no recovery)."""
    import math
    from unittest.mock import MagicMock, AsyncMock, patch
    from nmem_sym import plasticity as P, config

    th = math.radians(18.2)   # cos(th)=0.95, cos(2th)=0.805
    def pad(v):
        return v + [0.0] * (384 - len(v))
    A = pad([1.0, 0.0])
    B = pad([math.cos(th), math.sin(th)])
    C = pad([math.cos(2 * th), math.sin(2 * th)])
    # sanity: the arc is exactly the non-transitive case the greedy counter mishandles.
    assert abs(sum(a * b for a, b in zip(A, B)) - 0.95) < 0.01
    assert sum(a * b for a, b in zip(A, C)) < 0.9

    conn = await asyncpg.connect(_DSN)
    old_enabled = config.settings.edge_recovery_enabled
    old_min = config.settings.edge_recovery_min_confirmations
    try:
        await _fresh(conn)
        await conn.execute("ALTER TABLE nmem_long_term_memory ADD COLUMN IF NOT EXISTS embedding vector(384)")
        await conn.execute("CREATE TABLE IF NOT EXISTS nmem_journal_entries "
                           "(id BIGSERIAL PRIMARY KEY, entry_type TEXT)")
        await conn.execute("DELETE FROM nmem_long_term_memory")
        config.settings.edge_recovery_enabled = True
        config.settings.edge_recovery_min_confirmations = 2
        emb = MagicMock(); emb.embed = MagicMock(return_value=A)   # query at A → all three are candidates (>0.5)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, str(A))

        s, t = await node("arc_s"), await node("arc_t")
        edge = await conn.fetchval(
            "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
            "groundedness, ltd_score, myelinated, last_ltd_cause) "
            "VALUES ($1,$2,'treats',0.05,0.7,1,0.9,FALSE,'contradiction') RETURNING id", s, t)
        for content, vec in (("paraphrase A", A), ("paraphrase B", B), ("paraphrase C", C)):
            await conn.execute(
                "INSERT INTO nmem_long_term_memory (content, embedding) VALUES ($1,$2::vector)",
                content, str(vec))

        async def confirm_all(backends, model, relationship, candidates, *, mode):
            return [c["id"] for c in candidates]

        with patch.object(P, "_judge_edge_relation", confirm_all), \
             patch.object(P, "viz_emit", AsyncMock()):
            stats = await P.revalidate_suppressed_edges(
                conn, emb, vllm_backends=["http://x"], vllm_model="m")

        assert stats["recovered"] == 0, stats   # single-linkage → 1 distinct claim < 2
        r = await conn.fetchrow("SELECT weight, ltd_score FROM symbol_edges WHERE id=$1", edge)
        assert r["weight"] == 0.05 and r["ltd_score"] == 0.9   # untouched
    finally:
        config.settings.edge_recovery_enabled = old_enabled
        config.settings.edge_recovery_min_confirmations = old_min
        await conn.close()


async def test_ltm_observation_marks_capped_rows_seen():
    """T115: rows the grounding check evaluated but DROPPED past the per-pass [:3] count cap must still be
    returned as 'seen', so a dropped confirming row can't be re-counted — or picked up by the separate
    refute_when search and counted as REFUTING — on a later cycle (one memory inflating BOTH sides). The
    cap limits the COUNT, not which rows are spent."""
    import datetime as _dt
    from unittest.mock import MagicMock
    from nmem_sym import hypothesis as H

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("ALTER TABLE nmem_long_term_memory ADD COLUMN IF NOT EXISTS embedding vector(384)")
        await conn.execute("CREATE TABLE IF NOT EXISTS nmem_journal_entries "
                           "(id BIGSERIAL PRIMARY KEY, entry_type TEXT)")
        await conn.execute("DELETE FROM nmem_long_term_memory")
        vec = str([0.2] * 384)
        emb = MagicMock(); emb.embed = MagicMock(return_value=[0.2] * 384)
        # 5 confirming rows, all matching watch_for (and refute_when — same mocked embedding).
        for i in range(5):
            await conn.execute(
                "INSERT INTO nmem_long_term_memory (content, embedding) VALUES ($1,$2::vector)",
                f"observation {i}", vec)
        row = {"id": 9999, "created_at": _dt.datetime(2020, 1, 1), "description": "belief"}
        predicate = {"kind": "ltm_observation", "watch_for": "x", "refute_when": "y"}

        # Tier 2 (embedding-only) path: llm_ctx=None. All 5 rows are confirming.
        c, r, new_ids = await H._check_ltm_observation(
            conn, emb, row, predicate, 0.5, "confirms", set(), llm_ctx=None)
        assert c == 3, c                          # count capped at 3
        assert r == 0, r                          # refute_when rows all already-confirming → excluded
        assert len(set(new_ids)) == 5, new_ids    # but ALL 5 evaluated rows are marked seen, not just 3

        # Next cycle: with those 5 in seen_ids, nothing is re-counted and nothing flips to refuting.
        c2, r2, _ = await H._check_ltm_observation(
            conn, emb, row, predicate, 0.5, "confirms", set(new_ids), llm_ctx=None)
        assert c2 == 0 and r2 == 0, (c2, r2)
    finally:
        await conn.close()


async def test_evidence_pass_cap_follows_threshold():
    """T115 review Finding 1: the per-pass count cap is SIZED TO THE THRESHOLDS, not a bare 3. Since rows
    past the cap are marked seen (spent permanently), a cap below the threshold would starve a hypothesis
    whose exactly-threshold evidence all arrived in one batch. With threshold=5 and 5 same-batch confirming
    rows, all 5 must count in one pass (previously it would cap at 3 and discard 2 forever)."""
    import datetime as _dt
    from unittest.mock import MagicMock
    from nmem_sym import hypothesis as H, config

    conn = await asyncpg.connect(_DSN)
    old = config.settings.hypothesis_evidence_threshold
    try:
        await _fresh(conn)
        await conn.execute("ALTER TABLE nmem_long_term_memory ADD COLUMN IF NOT EXISTS embedding vector(384)")
        await conn.execute("CREATE TABLE IF NOT EXISTS nmem_journal_entries "
                           "(id BIGSERIAL PRIMARY KEY, entry_type TEXT)")
        await conn.execute("DELETE FROM nmem_long_term_memory")
        config.settings.hypothesis_evidence_threshold = 5
        vec = str([0.2] * 384)
        emb = MagicMock(); emb.embed = MagicMock(return_value=[0.2] * 384)
        for i in range(5):
            await conn.execute(
                "INSERT INTO nmem_long_term_memory (content, embedding) VALUES ($1,$2::vector)", f"o{i}", vec)
        row = {"id": 9998, "created_at": _dt.datetime(2020, 1, 1), "description": "belief"}
        predicate = {"kind": "ltm_observation", "watch_for": "x"}
        c, r, new_ids = await H._check_ltm_observation(
            conn, emb, row, predicate, 0.5, "confirms", set(), llm_ctx=None)
        assert c == 5, f"cap must follow threshold (5), got {c}"
        assert len(set(new_ids)) == 5
    finally:
        config.settings.hypothesis_evidence_threshold = old
        await conn.close()


def test_schema_boost_math_and_match():
    """T118: interpolate-toward-certainty math (bounded, headroom-scaled) + exact-sequence match helper."""
    from nmem_sym import prediction as P, config
    old = config.settings.schema_prediction_boost_weight
    try:
        config.settings.schema_prediction_boost_weight = 0.3
        assert abs(P._schema_boosted_confidence(0.5, 0.8) - 0.62) < 1e-9   # 0.5 + (1-0.5)*0.3*0.8
        assert P._schema_boosted_confidence(0.9, 1.0) <= 1.0               # bounded at 1.0
        patterns = {("treats", "causes"): 0.8}
        assert P._maybe_schema_boost(0.5, ["treats", "causes"], patterns) == round(0.62, 4)
        assert P._maybe_schema_boost(0.5, ["treats"], patterns) == 0.5             # partial → no match
        assert P._maybe_schema_boost(0.5, ["causes", "treats"], patterns) == 0.5   # order matters
        assert P._maybe_schema_boost(0.5, ["treats", "causes"], {}) == 0.5         # empty map → no-op
        # F1: a sub-store-threshold outcome is NOT boosted (never persisted → must not drive decisions).
        assert P._maybe_schema_boost(0.29, ["treats", "causes"], patterns, min_conf=0.3) == 0.29
        assert P._maybe_schema_boost(0.5, ["treats", "causes"], patterns, min_conf=0.3) == round(0.62, 4)
    finally:
        config.settings.schema_prediction_boost_weight = old


async def test_active_schema_patterns_gated_and_filtered():
    """T118: the schema-pattern map is gated by the flags and filters to active + confidence >= min."""
    from nmem_sym import prediction as P, config, schema_induction as SI
    conn = await asyncpg.connect(_DSN)
    oe = config.settings.schema_prediction_boost_enabled
    ose = config.settings.schemas_enabled
    omc = config.settings.schema_min_confidence
    omi = config.settings.schema_min_instances
    try:
        await _fresh(conn)
        await conn.execute(SI.SCHEMAS_TABLE_SQL)
        await conn.execute("DELETE FROM symbol_analogies")   # FK → symbol_schemas; clear before schemas
        await conn.execute("DELETE FROM symbol_schemas")
        await conn.execute(
            "INSERT INTO symbol_schemas (name, edge_pattern, pattern_length, confidence, status, instance_count) VALUES "
            "('s1','[\"treats\",\"causes\"]'::jsonb,2,0.8,'active',8),"
            "('s2','[\"a\"]'::jsonb,1,0.1,'active',8),"          # below min_confidence → filtered
            "('s3','[\"b\"]'::jsonb,1,0.9,'archived',8),"        # not active → filtered
            "('s4','[\"c\"]'::jsonb,1,0.9,'active',1)")          # under-supported (instance_count < min) → filtered
        config.settings.schema_min_confidence = 0.3
        config.settings.schema_min_instances = 5
        config.settings.schemas_enabled = True
        config.settings.schema_prediction_boost_enabled = False
        assert await P._active_schema_patterns(conn) == {}      # flag off → {}
        config.settings.schema_prediction_boost_enabled = True
        m = await P._active_schema_patterns(conn)
        assert m == {("treats", "causes"): 0.8}, m             # only the active, sufficiently-confident one
    finally:
        config.settings.schema_prediction_boost_enabled = oe
        config.settings.schemas_enabled = ose
        config.settings.schema_min_confidence = omc
        config.settings.schema_min_instances = omi
        await conn.close()


async def test_store_predictions_persists_raw_not_boosted_confidence():
    """T118 loop-safety: store_predictions persists the RAW base_confidence, not the in-memory boost — so
    schema confidence (the mean of its instances' confidence) can never feed itself into a loop."""
    from types import SimpleNamespace
    from nmem_sym.prediction import (PredictionPlugin, PredictionConfig,
                                     PredictedOutcome, PredictionResult)
    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        cfg = PredictionConfig()
        cfg.min_confidence_to_store = 0.0
        cfg.novelty_gate_enabled = False
        graph = SimpleNamespace(pool=conn, vllm_backends=None, vllm_model=None,
                                embedder=SimpleNamespace(embed=lambda _t: [0.0] * 384))
        p = PredictionPlugin(graph, cfg)
        nid = await conn.fetchval(
            "INSERT INTO symbol_nodes (label,node_type,normalized_label) "
            "VALUES ('o','entity','o') RETURNING id")
        outcome = PredictedOutcome(
            node_id=nid, label="o", node_type="entity", outcome_type="risk",
            confidence=0.72, path_reliability=0.5, activation_strength=0.6,   # 0.72 = the in-memory boost
            causal_chain=["treats", "causes"], path_labels=["a", "o"], path_node_ids=[nid],
            path_edge_ids=[], uncertain=False, base_confidence=0.6)           # 0.6 = the RAW value
        result = PredictionResult(action="do X")
        result.risks.append(outcome)
        ids = await p.store_predictions(result, [0.0] * 384, source="test")
        assert ids, "prediction should have been stored"
        stored = await conn.fetchval("SELECT confidence FROM symbol_predictions WHERE id=$1", ids[0])
        assert abs(stored - 0.6) < 1e-6, f"expected RAW 0.6, got {stored} (boost leaked into storage)"
    finally:
        await conn.close()


async def test_create_alias_edge_preserves_ltd_weight():
    """T116: re-running clustering on the same pair must NOT restore an LTD-weakened related_to edge —
    weight is plasticity-owned. Corroboration rides on confidence; groundedness is not inflated."""
    from nmem_sym import cluster as C, plasticity as P

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label) "
                "VALUES ($1,'entity',lower($1)) RETURNING id", label)

        a, b = await node("alpha"), await node("beta")
        await C.create_alias_edge(conn, a, b, 0.8, dry_run=False)
        eid = await conn.fetchval(
            "SELECT id FROM symbol_edges WHERE source_id=$1 AND target_id=$2 AND edge_type='related_to'", a, b)
        g0 = await conn.fetchval("SELECT groundedness FROM symbol_edges WHERE id=$1", eid)

        await P.apply_ltd(conn, [eid], strength=0.3, emit=False)   # negative outcomes weaken it
        w_ltd = await conn.fetchval("SELECT weight FROM symbol_edges WHERE id=$1", eid)
        assert w_ltd < 0.8

        # Re-cluster the SAME pair, even at a HIGHER similarity — weight must stay put.
        await C.create_alias_edge(conn, a, b, 0.95, dry_run=False)
        r = await conn.fetchrow("SELECT weight, confidence, groundedness FROM symbol_edges WHERE id=$1", eid)
        assert r["weight"] == w_ltd, "LTD weight was clobbered by re-clustering"
        assert r["confidence"] == 0.95, "confidence should refresh to the higher similarity"
        assert r["groundedness"] == g0, "groundedness must not inflate on re-cluster"
    finally:
        await conn.close()


async def test_self_model_edge_preserves_ltd_weight_and_idempotent_groundedness():
    """T116: a self-model reassessment must NOT restore an LTD-weakened self edge (weight is
    plasticity-owned), and must NOT inflate groundedness every cycle (idempotent per source ref) —
    previously `weight=GREATEST(...)` + a naked `groundedness+1` with `source_ids='[]'`."""
    from unittest.mock import MagicMock
    from nmem_sym import self_model as SM, plasticity as P, config

    conn = await asyncpg.connect(_DSN)
    old_min = config.settings.self_model_min_evidence
    old_thr = config.settings.self_model_capability_threshold
    try:
        await _fresh(conn)
        config.settings.self_model_min_evidence = 5
        config.settings.self_model_capability_threshold = 0.7
        central = await conn.fetchval(
            "INSERT INTO symbol_nodes (label, node_type, normalized_label) "
            "VALUES ('bht','concept','bht') RETURNING id")
        stats = {"domain_accuracy": {}, "node_types": {}, "concept_clusters": [
            {"label": "black hole thermodynamics", "node_ids": [central], "central_node_id": central,
             "size": 4, "avg_groundedness": 5.0, "confirmed": 8, "refuted": 0, "expired": 1,
             "total": 9, "accuracy": 0.889}]}
        emb = MagicMock(); emb.embed = MagicMock(return_value=[0.0] * 384)

        caps, _ = await SM.derive_assessments(conn, stats, emb)
        assert len(caps) == 1
        eid = await conn.fetchval(
            "SELECT id FROM symbol_edges WHERE target_id=$1 "
            "AND edge_type IN ('self_capable_of','self_limited_by','self_covers')", central)
        assert eid is not None, "self-model edge was not created"
        erow = await conn.fetchrow("SELECT groundedness, source_ids FROM symbol_edges WHERE id=$1", eid)
        g0, src0 = erow["groundedness"], erow["source_ids"]
        assert g0 == 1, g0
        assert src0 not in (None, "[]"), f"self-model edge has no provenance: {src0!r}"   # not empty '[]'

        await P.apply_ltd(conn, [eid], strength=0.3, emit=False)
        w_ltd = await conn.fetchval("SELECT weight FROM symbol_edges WHERE id=$1", eid)

        # Re-run the SAME assessment → conflict path.
        await SM.derive_assessments(conn, stats, emb)
        r = await conn.fetchrow("SELECT weight, groundedness FROM symbol_edges WHERE id=$1", eid)
        assert r["weight"] == w_ltd, "LTD weight clobbered by reassessment"
        assert r["groundedness"] == g0, "groundedness inflated on reassessment (non-idempotent)"
    finally:
        config.settings.self_model_min_evidence = old_min
        config.settings.self_model_capability_threshold = old_thr
        await conn.close()


async def test_schema_gaps_mint_bounded_deduped_exploration_goals():
    """T069: mint_gap_goals turns schema gaps into owner-scoped `schema_gap` exploration goals,
    bounded per cycle, and deduped so a re-found gap does not re-mint (pre-T069 the gap list was
    discarded and only the count fed drive pressure)."""
    import hashlib
    from unittest.mock import MagicMock
    from nmem_sym import schema_induction as SI, config

    from nmem_sym import goals as _goals
    conn = await asyncpg.connect(_DSN)
    old_cap = config.settings.schema_gap_goals_max_per_cycle
    try:
        await _fresh(conn)
        # schema.sql's symbol_goals lacks plan_state/attempts; GOALS_TABLE_SQL's ALTERs add them
        # (the goals module runs this at setup live). Match test_goal_dedup's harness.
        await conn.execute(_goals.GOALS_TABLE_SQL)
        await conn.execute("DELETE FROM symbol_goals")

        emb = MagicMock()
        emb.embed = lambda text: [1.0 if i == int(hashlib.md5(text.encode()).hexdigest(), 16) % 384
                                  else 0.0 for i in range(384)]
        gaps = [
            {"schema_id": 1, "schema_name": "s1", "partial_nodes": [10, 11, 12],
             "partial_labels": ["a", "b", "c"], "missing_edge_type": "causes"},
            {"schema_id": 1, "schema_name": "s1", "partial_nodes": [20, 21, 22],
             "partial_labels": ["d", "e", "f"], "missing_edge_type": "prevents"},
            {"schema_id": 2, "schema_name": "s2", "partial_nodes": [30, 31],
             "partial_labels": ["g", "h"], "missing_edge_type": "treats"},
        ]
        old_open = config.settings.schema_gap_goals_max_open
        config.settings.schema_gap_goals_max_per_cycle = 2
        config.settings.schema_gap_goals_max_open = 20

        minted = await SI.mint_gap_goals(conn, emb, gaps, owner="michelle")
        assert minted == 2, "must be bounded to the per-cycle cap (2 of 3 gaps)"
        rows = await conn.fetch(
            "SELECT objective, source_type, owner_agent FROM symbol_goals WHERE source_type='schema_gap'")
        assert len(rows) == 2
        assert all(r["owner_agent"] == "michelle" for r in rows)
        assert any("causes" in r["objective"] and "'c'" in r["objective"] for r in rows)

        # Window ADVANCES: the still-unexplored 3rd gap is minted next cycle (the 2 already-minted
        # gaps are structurally skipped rather than re-offered).
        assert await SI.mint_gap_goals(conn, emb, gaps, owner="michelle") == 1
        # Now all three have open goals → structural dedup → no new goals.
        assert await SI.mint_gap_goals(conn, emb, gaps, owner="michelle") == 0
        # RELABELED gaps (same partial_nodes, different labels) — structural dedup keys on node ids,
        # NOT label text, so the same structural gaps must still not re-mint.
        relabelled = [dict(g, partial_labels=[x.upper() for x in g["partial_labels"]]) for g in gaps]
        assert await SI.mint_gap_goals(conn, emb, relabelled, owner="michelle") == 0
        n_after = await conn.fetchval(
            "SELECT count(*) FROM symbol_goals WHERE source_type='schema_gap'")
        assert n_after == 3, "a re-found or relabeled gap must not mint a duplicate goal"

        # STOCK cap: with 3 already open and the cap at 3, a brand-new gap must NOT mint.
        config.settings.schema_gap_goals_max_open = 3
        fresh_gap = [{"schema_id": 9, "schema_name": "s9", "partial_nodes": [90, 91],
                      "partial_labels": ["y", "z"], "missing_edge_type": "blocks"}]
        assert await SI.mint_gap_goals(conn, emb, fresh_gap, owner="michelle") == 0
        assert await conn.fetchval(
            "SELECT count(*) FROM symbol_goals WHERE source_type='schema_gap'") == 3
    finally:
        config.settings.schema_gap_goals_max_per_cycle = old_cap
        config.settings.schema_gap_goals_max_open = old_open
        await conn.close()


async def test_schema_gap_detection_walks_the_full_chain():
    """T066: for a >=3-edge schema, gap detection must match the FULL partial chain (the first k-1
    edges) and check the LAST matched node for the final edge — not match only the first edge and
    then check the wrong (second) node. Exercises a real 3-node gap, a complete chain (not a gap),
    and a decoy the OLD first-edge-only code would have falsely reported."""
    import json
    from unittest.mock import AsyncMock, patch
    from nmem_sym import schema_induction as SI

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        # _fresh doesn't clear schemas/analogies; delete analogies first (FK to symbol_schemas).
        await conn.execute("DELETE FROM symbol_analogies; DELETE FROM symbol_schemas")
        vec = str([0.0] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        async def edge(s, t, et):
            await conn.execute(
                "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, "
                "groundedness) VALUES ($1,$2,$3,0.5,0.5,1)", s, t, et)

        await conn.execute(
            "INSERT INTO symbol_schemas (name, edge_pattern, pattern_length, role_types, status, "
            "instance_count, confidence) "
            "VALUES ('t066', $1::jsonb, 3, '[\"*\",\"*\",\"*\",\"*\"]'::jsonb, 'active', 100, 0.9)",
            json.dumps(["e0", "e1", "e2"]))

        # REAL gap: a0 -e0-> a1 -e1-> a2, and a2 has NO outgoing e2 → gap = [a0, a1, a2].
        a0, a1, a2 = await node("a0"), await node("a1"), await node("a2")
        await edge(a0, a1, "e0"); await edge(a1, a2, "e1")
        # COMPLETE chain: b0 -e0-> b1 -e1-> b2 -e2-> b3  → NOT a gap (b2 has e2).
        b0, b1, b2, b3 = await node("b0"), await node("b1"), await node("b2"), await node("b3")
        await edge(b0, b1, "e0"); await edge(b1, b2, "e1"); await edge(b2, b3, "e2")
        # DECOY: d0 -e0-> dx, and dx has NO e1 (so no partial chain) and NO e2. The OLD code
        # (match e0 only, check target for the LAST edge) would report [d0, dx] as a gap; the
        # corrected full-chain walk must NOT, because dx never continues via e1.
        d0, dx = await node("d0"), await node("dx")
        await edge(d0, dx, "e0")

        with patch.object(SI, "viz_emit", AsyncMock()), patch.object(SI, "drive_emit", AsyncMock()):
            gaps = await SI.find_schema_gaps(conn)

        partials = [tuple(g["partial_nodes"]) for g in gaps if g["schema_name"] == "t066"]
        assert (a0, a1, a2) in partials, "the real 3-node chain gap was not detected"
        assert all(len(p) == 3 for p in partials), "a 3-edge schema gap must carry 3 partial nodes"
        assert not any(dx in p for p in partials), "the decoy (old-code false gap) leaked through"
        assert not any(p[0] == b0 for p in partials), "a complete chain was reported as a gap"
    finally:
        await conn.close()


async def test_prediction_outcome_hypothesis_graded_by_linked_prediction():
    """T060: a prediction_outcome hypothesis (previously a no-op that stayed speculative forever) is
    graded by the resolution of predictions about the SAME nodes — linked by path_nodes overlap with
    a prediction's outcome_node_id / causal_path_nodes. Confirmed = confirming, refuted = refuting,
    polarity flips it, only post-formation resolutions count, and each prediction is deduped."""
    import json
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock
    from nmem_sym import hypothesis as H

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_predictions")
        vec = str([0.0] * 384)

        async def node(label):
            return await conn.fetchval(
                "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
                "VALUES ($1,'entity',lower($1),$2::vector) RETURNING id", label, vec)

        n1, n2, other = await node("a"), await node("b"), await node("z")
        formed = datetime.now(timezone.utc) - timedelta(days=5)

        async def prediction(status, *, outcome=None, path=None, resolved_days_ago):
            return await conn.fetchval(
                "INSERT INTO symbol_predictions (action_description, outcome_label, outcome_type, "
                "outcome_node_id, causal_path_nodes, activation_strength, path_reliability, "
                "confidence, status, resolved_at) "
                "VALUES ('act','out','effect',$1,$2::jsonb,0.5,0.5,0.5,$3,$4) RETURNING id",
                outcome, json.dumps(path or []), status,
                datetime.now(timezone.utc) - timedelta(days=resolved_days_ago))

        p_conf = await prediction("confirmed", path=[n1], resolved_days_ago=1)   # overlap via causal path
        p_ref = await prediction("refuted", outcome=n2, resolved_days_ago=1)      # overlap via outcome_node_id
        p_other = await prediction("confirmed", outcome=other, resolved_days_ago=1)  # no overlap
        p_stale = await prediction("confirmed", path=[n1], resolved_days_ago=10)   # resolved BEFORE formation

        emb = MagicMock()

        def row(nodes):
            return {"id": 1, "path_nodes": nodes, "created_at": formed}

        # Over n1+n2: sees the confirmed (confirming) and the refuted (refuting); excludes the
        # non-overlapping one and the one resolved before the hypothesis formed.
        c, r, ids = await H._check_via_predicate(
            conn, emb, row([n1, n2]), {"kind": "prediction_outcome", "polarity": "confirms"}, 0.6, set())
        assert c == 1 and r == 1, (c, r)
        assert p_conf in ids and p_ref in ids
        assert p_other not in ids and p_stale not in ids

        # polarity='refutes' (negation hypothesis) flips: a CONFIRMED prediction now REFUTES it.
        c2, r2, ids2 = await H._check_via_predicate(
            conn, emb, row([n1]), {"kind": "prediction_outcome", "polarity": "refutes"}, 0.6, set())
        assert c2 == 0 and r2 == 1 and p_conf in ids2

        # Dedup: a prediction already counted (in seen_ids) is not re-counted.
        c3, r3, ids3 = await H._check_via_predicate(
            conn, emb, row([n1]), {"kind": "prediction_outcome", "polarity": "confirms"}, 0.6, {p_conf})
        assert p_conf not in ids3 and c3 == 0
    finally:
        await conn.close()


async def test_self_confirmation_stats_excludes_prediction_outcome_hypotheses():
    """T060 collision guard: a grounded prediction_outcome hypothesis's evidence_ids hold PREDICTION
    ids, not LTM ids. self_confirmation_stats joins evidence_ids to nmem_long_term_memory, so without
    the exclusion a prediction id would spuriously match the unrelated LTM row of the same number and
    pollute the Phase-1 acceptance metric. A normal ltm_observation hypothesis is still counted."""
    import json
    from nmem_sym import hypothesis as H

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_hypotheses; DELETE FROM nmem_long_term_memory")
        # An LTM row whose id (777) will be reused as BOTH a prediction id and a real LTM evidence id.
        await conn.execute(
            "INSERT INTO nmem_long_term_memory (id, source_journal_id, content) VALUES (777, 1, 'x')")

        async def hyp(kind, evidence_ids):
            await conn.execute(
                "INSERT INTO symbol_hypotheses (description, path_nodes, test_predicate, status, "
                "evidence_ids, created_at) VALUES ('h','[1]'::jsonb,$1::jsonb,'grounded',$2::jsonb,NOW())",
                json.dumps({"kind": kind}), json.dumps(evidence_ids))

        await hyp("prediction_outcome", [777])   # 777 = a prediction id → must NOT join to LTM 777
        await hyp("ltm_observation", [777])      # 777 = a real LTM id → SHOULD be counted

        out = await H.self_confirmation_stats(_Pool(conn))
        assert out.get("evidence_rows") == 1, \
            f"expected only the ltm_observation hypothesis counted, got {out}"
    finally:
        await conn.close()


async def test_prediction_outcome_hypothesis_grounds_via_auto_ground():
    """T060 integration: three confirmed predictions about a speculative prediction_outcome
    hypothesis's nodes drive it to 'grounded' through the normal auto_ground_hypotheses machinery."""
    import json
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock
    from nmem_sym import hypothesis as H, config

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_predictions; DELETE FROM symbol_hypotheses")
        vec = str([0.0] * 384)
        n1 = await conn.fetchval(
            "INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding) "
            "VALUES ('a','entity','a',$1::vector) RETURNING id", vec)
        # Speculative prediction_outcome hypothesis inside the grounding age window (1d..7d old).
        pred = {"kind": "prediction_outcome", "anchors": ["a", "b"], "polarity": "confirms",
                "watch_for": "w", "temporal_scope": "persistent"}
        hid = await conn.fetchval(
            "INSERT INTO symbol_hypotheses (description, path_nodes, path_edges, novelty_score, "
            "plausibility, confidence, status, test_predicate, created_at) "
            "VALUES ('h',$1::jsonb,'[]'::jsonb,0.5,0.5,0.5,'speculative',$2::jsonb, "
            " NOW() - interval '2 days') RETURNING id",
            json.dumps([n1]), json.dumps(pred))
        thr = int(config.settings.hypothesis_evidence_threshold)
        for _ in range(thr):
            await conn.execute(
                "INSERT INTO symbol_predictions (action_description, outcome_label, outcome_type, "
                "outcome_node_id, causal_path_nodes, activation_strength, path_reliability, "
                "confidence, status, resolved_at) "
                "VALUES ('act','out','effect',$1,'[]'::jsonb,0.5,0.5,0.5,'confirmed',NOW())", n1)

        stats = await H.auto_ground_hypotheses(_Pool(conn), MagicMock())
        assert stats.confirmed >= 1, "three confirmed predictions should ground the hypothesis"
        assert await conn.fetchval(
            "SELECT status FROM symbol_hypotheses WHERE id=$1", hid) == "grounded"
    finally:
        await conn.close()


async def test_grounded_belief_revalidates_then_lapses():
    """T058 end-to-end: revalidate_grounded_beliefs accrues FRESH refuting evidence on a
    grounded-current persistent belief (accumulate-only — no status change, no plasticity), then
    lapse_hypotheses_no_longer_holding closes it as a regime change. Previously structurally dead:
    auto_ground_hypotheses only scanned speculative rows, so a grounded belief's evidence_refuting
    was frozen and lapse could never fire. A `point` belief is left untouched (cannot lapse)."""
    from unittest.mock import MagicMock, patch
    from datetime import datetime, timedelta, timezone
    from nmem_sym import config, hypothesis as H

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_hypotheses")
        thresh = int(config.settings.hypothesis_refutation_threshold)
        was = datetime.now(timezone.utc) - timedelta(days=30)

        persistent = await _hyp(
            conn, desc="x persistently causes y", status='grounded',
            predicate={"kind": "ltm_observation", "watch_for": "w", "refute_when": "r",
                       "falsifiable": True, "temporal_scope": "persistent"},
            refuting=thresh - 1, valid_from=was)
        point = await _hyp(
            conn, desc="x happened once", status='grounded',
            predicate={"kind": "ltm_observation", "watch_for": "w", "refute_when": "r",
                       "falsifiable": True, "temporal_scope": "point"},
            refuting=thresh - 1, valid_from=was)

        # One fresh refuting observation this pass — patched so the test doesn't depend on the LTM
        # table / embedding search (those are covered by the grounding tests). The persistent-only
        # guard means this must be called for `persistent` and NOT for `point`.
        async def fake_check(pool, embedder, row, predicate, sim, seen_ids, llm_ctx=None):
            return (0, 1, [90001])
        with patch.object(H, "_check_via_predicate", fake_check):
            stats = await H.revalidate_grounded_beliefs(_Pool(conn), MagicMock())

        assert stats["checked"] == 1, "only the persistent belief should be re-checked"
        assert stats["refuting_added"] == 1

        r = await conn.fetchrow(
            "SELECT evidence_refuting, status, valid_until FROM symbol_hypotheses WHERE id=$1",
            persistent)
        assert r["evidence_refuting"] == thresh, "revalidation must accrue the fresh refuting evidence"
        assert r["status"] == "grounded" and r["valid_until"] is None, \
            "revalidation is accumulate-only — it must NOT transition or lapse the belief itself"
        # The point belief was skipped entirely — its evidence_refuting is untouched.
        assert await conn.fetchval(
            "SELECT evidence_refuting FROM symbol_hypotheses WHERE id=$1", point) == thresh - 1

        # Now the existing lapse sweep converts the crossed belief — status stays grounded (not
        # refuted, no LTD), the interval is closed, reason = regime change.
        out = await H.lapse_hypotheses_no_longer_holding(_Pool(conn))
        assert out["lapsed"] == 1
        r2 = await conn.fetchrow(
            "SELECT status, valid_until, closure_reason FROM symbol_hypotheses WHERE id=$1",
            persistent)
        assert r2["status"] == "grounded" and r2["valid_until"] is not None
        assert r2["closure_reason"] == "lapsed_regime_change"
    finally:
        await conn.close()


async def test_a_belief_that_stops_holding_lapses_rather_than_being_refuted():
    """The distinction a terminal status could not express.

    `refuted` means it never held — the belief was an error. `lapsed` means it
    held and the world moved on — the belief was CORRECT when formed. Recording a
    regime change as an error would train the agent to distrust its own
    well-evidenced conclusions.
    """
    from datetime import datetime, timedelta, timezone
    from nmem_sym import config, hypothesis as H

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_hypotheses")
        thresh = config.settings.hypothesis_refutation_threshold
        was = datetime.now(timezone.utc) - timedelta(days=30)

        persistent = await _hyp(
            conn, desc="x persistently causes y", status='grounded',
            predicate={"kind": "ltm_observation", "watch_for": "w",
                       "refute_when": "r", "falsifiable": True,
                       "temporal_scope": "persistent"},
            refuting=thresh, valid_from=was)
        # A single occurrence does not stop having happened.
        point = await _hyp(
            conn, desc="x happened once", status='grounded',
            predicate={"kind": "ltm_observation", "watch_for": "w",
                       "refute_when": "r", "falsifiable": True,
                       "temporal_scope": "point"},
            refuting=thresh, valid_from=was)

        out = await H.lapse_hypotheses_no_longer_holding(_Pool(conn))
        assert out["lapsed"] == 1, out

        row = await conn.fetchrow(
            "SELECT status, valid_from, valid_until, closure_reason "
            "FROM symbol_hypotheses WHERE id = $1", persistent)
        assert row["status"] == "grounded", (
            "a lapse must NOT be recorded as a refutation — the belief was right "
            "when it was formed")
        assert row["valid_until"] is not None, "the interval must be closed"
        assert row["valid_from"] is not None, "and it must have a start"
        assert row["valid_until"] > row["valid_from"]
        assert row["closure_reason"] == "lapsed_regime_change"

        assert await conn.fetchval(
            "SELECT valid_until FROM symbol_hypotheses WHERE id = $1",
            point) is None, "a point claim cannot lapse"

        # Current belief = grounded AND valid_until IS NULL, the same bitemporal
        # convention symbol_edges and the relational lane already use.
        assert await conn.fetchval(
            "SELECT count(*) FROM symbol_hypotheses "
            "WHERE status = 'grounded' AND valid_until IS NULL") == 1

        # Idempotent — a second sweep must not re-close the interval.
        before = row["valid_until"]
        await H.lapse_hypotheses_no_longer_holding(_Pool(conn))
        assert await conn.fetchval(
            "SELECT valid_until FROM symbol_hypotheses WHERE id = $1",
            persistent) == before
    finally:
        await conn.close()


async def test_a_retracted_edge_stops_confirming_a_hypothesis():
    """`symbol_edges` has carried valid_from/valid_until since the start and the
    symbolic lane never read them — all 2,308 of her edges have both NULL — so a
    retracted edge went on confirming a claim about the present forever."""
    from nmem_sym import hypothesis as H

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        await conn.execute("DELETE FROM symbol_hypotheses")
        vec = str([0.0] * 384)
        ids = []
        for label in ("alpha", "beta"):
            ids.append(await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness)
                   VALUES ($1,'concept',$1,$2::vector,3) RETURNING id""",
                label, vec))
        hid = await _hyp(conn, desc="alpha causes beta",
                         predicate={"kind": "edge_appearance",
                                    "anchors": ["alpha", "beta"],
                                    "expected_edge_type": "causes",
                                    "watch_for": "w", "refute_when": "r",
                                    "falsifiable": True})
        row = await conn.fetchrow(
            "SELECT id, created_at, description FROM symbol_hypotheses WHERE id=$1", hid)

        async def edge(valid_until):
            await conn.execute("DELETE FROM symbol_edges")
            await conn.execute(
                """INSERT INTO symbol_edges (source_id, target_id, edge_type,
                       groundedness, valid_until)
                   VALUES ($1,$2,'causes',3,$3)""", ids[0], ids[1], valid_until)

        from datetime import datetime, timedelta, timezone
        await edge(None)                       # still held
        c, r, _ = await H._check_edge_appearance(
            _Pool(conn), row, {"anchors": ["alpha", "beta"],
                               "expected_edge_type": "causes"}, "confirms", set())
        assert c == 1, "a live edge should confirm"

        await edge(datetime.now(timezone.utc) - timedelta(days=1))   # retracted
        c2, _r2, _ = await H._check_edge_appearance(
            _Pool(conn), row, {"anchors": ["alpha", "beta"],
                               "expected_edge_type": "causes"}, "confirms", set())
        assert c2 == 0, (
            "a retracted edge still confirmed the hypothesis; what was true then "
            "is not evidence about now")
    finally:
        await conn.close()
