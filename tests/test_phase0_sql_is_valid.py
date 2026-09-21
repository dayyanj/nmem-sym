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
        if "RETURNING id" in sql:
            return [{"id": 1}]
        return []

    async def fetchrow(self, sql, *args):
        self.sql.append((sql, args))
        if "competes_with" in sql:
            # Non-empty, or supersede_competitors returns before its UPDATE.
            return {"competes_with": [2, 3]}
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
    await H.supersede_competitors(pool, 1)  # its UPDATE ... RETURNING id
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
    def __init__(self, conn):
        self._c = conn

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
            assert not (set(c["node_ids"]) & set(goal_ids)), (
                "a goal-bookkeeping node reached a cluster")
        clustered = {i for c in clusters for i in c["node_ids"]}
        # The exclusion must not be so wide that it drops content. `goal_priorities`
        # and the SDG label both MENTION goals and are both real knowledge.
        for cid, label in zip(content_ids[3:], ("goal_priorities",
                                               "UN Sustainable Development Goal #3")):
            assert cid in clustered, (
                f"the exclusion is too wide — it dropped content node {label!r}")
    finally:
        await conn.close()


async def test_the_over_ceiling_branch_excludes_goal_nodes_too():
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
        goal_ids, content_ids = await _seed_cluster_graph(conn)
        # Below the number of nodes we pass, so the LIMIT branch is taken. The goal
        # nodes are the MOST grounded (9 vs 5), so an unfiltered ORDER BY
        # groundedness would hand them the whole budget.
        SM.CLUSTER_HARD_CEILING = 6
        clusters = await SM.cluster_concept_nodes(_Pool(conn), goal_ids + content_ids)
        assert clusters, "the over-ceiling branch returned nothing to assert on"
        for c in clusters:
            assert "goal #" not in c["label"].lower(), (
                f"over-ceiling branch leaked {c['label']!r} as a cluster label")
            assert not (set(c["node_ids"]) & set(goal_ids))
    finally:
        SM.CLUSTER_HARD_CEILING = original
        await conn.close()


async def test_duplication_metric_sees_every_fragmentation_family():
    """Distinct-label counting rated Michelle's 22-row / 5-assessment graph 1.00.

    Every family varies the label, which is why counting labels cannot see any of
    them. This reproduces all of them at once and asserts the metric reports the
    duplication, with the naive measure asserted as the control. It also pins the
    false positive a review found: a trailing parenthetical that is NOT a metric
    must not collapse two genuinely different labels.
    """
    from nmem_sym import self_model as SM

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)
        labels = [
            # 1. Enrichment chains — same assessment, different clause.
            ("I struggle with concept predictions BECAUSE: avg LTP 0.13", "self_limitation"),
            ("I struggle with concept predictions BECAUSE: avg LTP 0.21", "self_limitation"),
            ("I struggle with concept predictions BECAUSE: avg LTP 0.09; n=4", "self_limitation"),
            # 2. Legacy metric suffixes, from the real pre-fix templates.
            ("My accuracy on entity is improving (+23% over last 4 cycles)", "self_trend"),
            ("My accuracy on entity is improving (+31% over last 9 cycles)", "self_trend"),
            ("I have very few nodes about event (3 total)", "self_observation"),
            ("I have very few nodes about event (7 total)", "self_observation"),
            # 3. Goal ids.
            ("I'm good at predicting Goal #102 failure outcomes", "self_capability"),
            ("I'm good at predicting Goal #334 failure outcomes", "self_capability"),
            ("I'm good at predicting Goal #515 failure outcomes", "self_capability"),
            # The genuine, distinct assessments that must NOT be collapsed.
            ("I'm good at predicting entity outcomes", "self_capability"),
            ("I have dense knowledge about thermodynamics (physics)", "self_coverage"),
            ("I have dense knowledge about thermodynamics (chemistry)", "self_coverage"),
            # Two DIFFERENT real subjects that both contain a numbered goal.
            # Normalising "goal #N" anywhere in the label collapses them and
            # reports duplication 2.0 for two legitimate assessments.
            ("I have dense knowledge about UN Sustainable Development Goal #3",
             "self_coverage"),
            ("I have dense knowledge about UN Sustainable Development Goal #4",
             "self_coverage"),
        ]
        for label, ntype in labels:
            await conn.execute(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness)
                   VALUES ($1, $2, lower($1), $3::vector, 1)""",
                label, ntype, vec)

        naive = await conn.fetchval(
            """SELECT COUNT(*)::float / COUNT(DISTINCT normalized_label)
               FROM symbol_nodes WHERE node_type = ANY($1::text[]) AND NOT archived""",
            list(SM.ASSESSMENT_NODE_TYPES))
        assert naive == 1.0, (
            "control failed: these labels are meant to be all-distinct, which is "
            "exactly why the naive metric reported a healthy 1.00 on live data")

        stats = await SM.collect_stats(_Pool(conn))
        intro = stats["introspection"]
        assert "unavailable" not in intro, f"the metric query failed: {intro}"
        assert intro["assessments"] == 15
        # 4 fragmentation families collapse to 1 stem each (enrichment chain,
        # trend metric, node-count metric, goal-keyed) = 4, plus 5 genuinely
        # distinct = 9. Two pairs MUST stay apart: "(physics)"/"(chemistry)"
        # (the metric strips only recognised METRIC suffixes, not any trailing
        # parenthetical) and SDG "#3"/"#4" (the goal collapse fires only when the
        # EXTRACTED DOMAIN is bookkeeping in full, not when it merely contains a
        # numbered goal).
        assert intro["distinct_stems"] == 9, (
            f"stems: {intro['distinct_stems']} — either a family is not collapsed, "
            f"or two legitimate assessments were wrongly merged")
        assert intro["duplication"] == round(15 / 9, 2)
        assert intro["legacy_chained"] == 3, "the BECAUSE orphans must stay countable"
    finally:
        await conn.close()


async def test_the_legacy_self_label_sweep_is_guarded_and_repeatable():
    """Hygiene that runs every cycle, not a once-only migration.

    A migration archives nothing, because on the day it runs no stable replacement
    exists yet — those appear only once the fixed write path has run a few cycles.
    So the sweep lives in retention and must be safe to repeat.

    The P1 this test now pins: the guard is EQUALITY against a DERIVED canonical
    label, never a prefix. A review found `I have very few nodes about event` is a
    prefix of `I have very few nodes about event_sequence (3 total)`, so the
    prefix version archived a DIFFERENT domain's observation in favour of an
    unrelated one, on a groundedness tie, immediately.
    """
    from nmem_sym import dreamstate as DS

    conn = await asyncpg.connect(_DSN)
    try:
        await _fresh(conn)
        vec = str([0.0] * 384)

        async def add(label, ntype, grounded, archived=False):
            return await conn.fetchval(
                """INSERT INTO symbol_nodes (label, node_type, normalized_label,
                       embedding, groundedness, archived)
                   VALUES ($1, $2, lower($1), $3::vector, $4, $5) RETURNING id""",
                label, ntype, vec, grounded, archived)

        async def sweep():
            return (await DS.run_retention(_Pool(conn))).get("self_legacy_labels", 0)

        async def is_archived(nid):
            return await conn.fetchval(
                "SELECT archived FROM symbol_nodes WHERE id = $1", nid)

        # ── The prefix false positive. Different domains; must NEVER be archived.
        other_domain = await add(
            "I have very few nodes about event_sequence (3 total)",
            "self_observation", 3)
        await add("I have very few nodes about event", "self_observation", 3)
        assert await sweep() == 0, (
            "archived a DIFFERENT domain's observation: `…about event` is only a "
            "PREFIX of `…about event_sequence (3 total)`, not the same observation")
        assert await is_archived(other_domain) is False

        # ── An exact replacement, but only ARCHIVED: must not license anything.
        legacy = await add(
            "My accuracy on entity is improving (+23% over last 4 cycles)",
            "self_trend", 3)
        dead_twin = await add(
            "My accuracy on entity is improving", "self_trend", 7, archived=True)
        assert await sweep() == 0, "an archived replacement licensed the archive"
        assert await is_archived(legacy) is False

        # ── An UNDER-grounded replacement must not license it either, or the row
        #    holding the observation history would be the one retired.
        weak = await add("My accuracy on entity is improving", "self_trend", 1)
        assert await sweep() == 0, "a less-grounded replacement licensed the archive"

        await conn.execute(
            "UPDATE symbol_nodes SET groundedness = 7 WHERE id = $1", weak)
        assert await sweep() == 1, "an exact, grounded replacement exists; retire it"
        assert await is_archived(legacy) is True
        assert await conn.fetchval(
            "SELECT count(*) FROM symbol_nodes WHERE id = $1", legacy) == 1, (
            "the sweep must ARCHIVE — the row is the agent's observation history")
        assert await is_archived(dead_twin) is True, "unrelated rows must not move"

        assert await sweep() == 0, "not idempotent — it runs every retention cycle"

        # ── The RENAMED families. A suffix strip can never reach their
        #    replacement, so without an explicit mapping these survive forever —
        #    which is what the first version of this sweep did.
        bridge = await add("My integration bridge has 4 errors", "self_observation", 2)
        hit = await add("My hypothesis hit rate dropped from 100% to 50%",
                        "self_observation", 2)
        assert await sweep() == 0, "no replacement exists yet; both must wait"
        await add("My integration bridge is reporting errors", "self_observation", 5)
        await add("My hypothesis hit rate is dropping", "self_observation", 5)
        assert await sweep() == 2, (
            "the renamed replacements exist; both legacy rows must retire")
        assert await is_archived(bridge) is True
        assert await is_archived(hit) is True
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


async def test_the_built_derivation_sql_maps_every_template():
    """The coverage test that runs the SHIPPED SQL, not a Python copy of it.

    Review replaced `legacy_to_canonical_sql` with a function returning its input
    unchanged and the previous version of this test STILL PASSED, because it
    re-implemented the derivation in Python from the constants. That is the same
    defect class as "a fake pool cannot validate SQL", which this file exists to
    close. So the expression is built and evaluated by Postgres.
    """
    from nmem_sym import self_model as SM

    # (label as written before fcc4417, label written today)
    pairs = [
        ("I have very few nodes about event (3 total)",
         "I have very few nodes about event"),
        ("My predictions about concept are often wrong (accuracy: 40%)",
         "My predictions about concept are often wrong"),
        ("My predictions about entity are reliable (accuracy: 90%)",
         "My predictions about entity are reliable"),
        ("My accuracy on entity is improving (+23% over last 4 cycles)",
         "My accuracy on entity is improving"),
        ("My accuracy on entity is degrading (-8% over last 11 cycles)",
         "My accuracy on entity is degrading"),
        ("I'm fixated on the curiosity drive — it fired 9 times consecutively",
         "I'm fixated on the curiosity drive"),
        ("I'm neglecting the social drive — pressure was high 4 times but it never fired",
         "I'm neglecting the social drive"),
        ("My attention is skewed toward curiosity — it accounts for 61% of all drive firings",
         "My attention is skewed toward curiosity"),
        ("Agent 'michelle' is strong in a, b (30 total symbols)",
         "Agent 'michelle' is strong in a, b"),
        ("Knowledge is heavily concentrated in agent 'a' (30 symbols) vs 'b' (4 symbols)",
         "Knowledge is heavily concentrated in agent 'a' vs 'b'"),
        # The RENAMES: no strip can reach these.
        ("My integration bridge has 4 errors",
         "My integration bridge is reporting errors"),
        ("My hypothesis hit rate dropped from 100% to 50%",
         "My hypothesis hit rate is dropping"),
        # The cascade review found: the count is stripped, and a chained rule then
        # ate the domain's own parenthetical. The domain must survive verbatim.
        ("I have very few nodes about Unicode block (128 symbols) (3 total)",
         "I have very few nodes about Unicode block (128 symbols)"),
        # Matches no template, so it is NOT legacy and must be returned unchanged.
        ("My predictions about Unicode (128 symbols) vs ASCII are reliable",
         "My predictions about Unicode (128 symbols) vs ASCII are reliable"),
        ("I have very few nodes about event_sequence",
         "I have very few nodes about event_sequence"),
    ]

    conn = await asyncpg.connect(_DSN)
    try:
        expr = SM.legacy_to_canonical_sql("v.label")
        rows = await conn.fetch(
            f"SELECT v.label, {expr} AS canonical "
            f"FROM unnest($1::text[]) AS v(label)",
            [legacy for legacy, _ in pairs])
        got = {r["label"]: r["canonical"] for r in rows}
        wrong = [(lg, got[lg], want) for lg, want in pairs if got[lg] != want]
        assert not wrong, "\n".join(
            f"{lg!r}\n  got  {g!r}\n  want {w!r}" for lg, g, w in wrong)

        # And every canonical form must be STABLE: deriving it again changes
        # nothing, or the sweep would treat today's label as legacy.
        canon = sorted({w for _, w in pairs})
        rows2 = await conn.fetch(
            f"SELECT v.label, {expr} AS canonical "
            f"FROM unnest($1::text[]) AS v(label)", canon)
        unstable = [(r["label"], r["canonical"]) for r in rows2
                    if r["label"] != r["canonical"]]
        assert not unstable, f"current labels treated as legacy: {unstable}"
    finally:
        await conn.close()


async def test_no_two_labels_derive_to_the_same_canonical():
    """The property that makes the equality guard sound.

    If two DIFFERENT labels derive to one canonical string, equality stops meaning
    "the same observation" and the sweep archives an unrelated row — the defect
    that blocked two review rounds, in its general form rather than one
    counterexample. The domains below are adversarial on purpose: they are shaped
    like metrics, carry quotes, em dashes and nested parentheses, because the
    domain slot is an unconstrained interpolation fed by an LLM-extracted cluster
    label and can contain any of that.

    Derived by POSTGRES using the built expression, not by a Python copy of it.
    """
    import itertools
    import re as _re
    from nmem_sym import self_model as SM

    domains = [
        "event", "event_sequence", "concept",
        "Unicode block (128 symbols)", "thing (3 total)", "x (accuracy: 40%)",
        "a' is strong in b", "drive — it fired 2 times consecutively",
        "'quoted'", "a (30 symbols) vs 'b' (4 symbols)",
    ]
    labels = set()
    for pat, _rep in SM._LEGACY_TEMPLATES:
        n = _re.compile(pat).groups
        body = pat[1:-1].replace(r'\(', '(').replace(r'\)', ')')
        body = _re.sub(r'\[0-9\]\+', '7', body).replace('[+-]?', '+')
        if n == 0:
            labels.add(body)
            continue
        for combo in itertools.product(domains, repeat=n):
            s = body
            for d in combo:
                s = s.replace('(.+)', d, 1)
            labels.add(s)
    # What the CURRENT writers emit must never be treated as legacy, or the sweep
    # would hunt for a replacement for today's own label.
    current = [
        "I have very few nodes about event",
        "My predictions about concept are often wrong",
        "My predictions about entity are reliable",
        "My accuracy on entity is improving", "My accuracy on entity is degrading",
        "I'm fixated on the curiosity drive", "I'm neglecting the social drive",
        "My attention is skewed toward curiosity",
        "Agent 'michelle' is strong in a, b",
        "Knowledge is heavily concentrated in agent 'a' vs 'b'",
        "My integration bridge is reporting errors",
        "My hypothesis hit rate is dropping",
        "I'm good at predicting entity outcomes",
        "I struggle with concept predictions",
        "I have dense knowledge about thermodynamics",
        "I have sparse coverage of chemistry",
    ]

    conn = await asyncpg.connect(_DSN)
    try:
        expr = SM.legacy_to_canonical_sql("v.label")
        rows = await conn.fetch(
            f"SELECT v.label, {expr} AS canonical "
            f"FROM unnest($1::text[]) AS v(label)",
            sorted(labels) + current)
        seen, collisions = {}, []
        for r in rows:
            label, canonical = r["label"], r["canonical"]
            if label in current:
                assert canonical == label, (
                    f"a CURRENT label is treated as legacy: {label!r} -> {canonical!r}")
                continue
            if canonical == label:
                continue
            if canonical in seen and seen[canonical] != label:
                collisions.append((seen[canonical], label, canonical))
            seen[canonical] = label
        assert not collisions, "\n".join(
            f"{a!r}\nand {b!r}\nboth derive to {c!r}" for a, b, c in collisions[:5])
        assert len(seen) > 200, (
            f"only {len(seen)} labels exercised the derivation — the generator "
            f"stopped matching the templates, so this proves nothing")
    finally:
        await conn.close()
