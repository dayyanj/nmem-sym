"""Phase 0 — honest belief-revision instrumentation.

These tests exist to stop the specific failure that let the hypothesis loop
look healthy for six months while confirming itself: a metric that reports a
confident number when the honest answer is "unknown" or "nothing happened".

Every test below asserts a NEGATIVE — that we do NOT fabricate a rate — which
is the property the pre-Phase-0 code violated.
"""
import pytest

from nmem_sym import config
from nmem_sym.hypothesis import (
    classify_endpoints,
    ledger_rates,
    live_edge_vocabulary,
    record_verdict,
    record_verdicts_bulk,
    self_confirmation_stats,
    self_model_endpoint_rate,
    unfalsifiable_predicate_rate,
)


class _Pool:
    """Minimal asyncpg-shaped fake. Routes by a distinctive SQL fragment."""

    def __init__(self, *, fetch_map=None, row_map=None, fail=False):
        self._fetch = fetch_map or {}
        self._rows = row_map or {}
        self.executed = []
        self.last_fetchrow_sql = ""
        self._fail = fail

    def _match(self, table, sql):
        if self._fail:
            raise RuntimeError("relation does not exist")
        for key, val in table.items():
            if key in sql:
                return val
        return None

    async def fetch(self, sql, *args):
        return self._match(self._fetch, sql) or []

    async def fetchrow(self, sql, *args):
        self.last_fetchrow_sql = sql
        return self._match(self._rows, sql)

    async def execute(self, sql, *args):
        if self._fail:
            raise RuntimeError("relation does not exist")
        self.executed.append((sql, args))
        return "INSERT 0 1"


# ── live_edge_vocabulary: read the deployment, never a constant ──

@pytest.mark.asyncio
async def test_vocabulary_is_read_from_the_live_graph_not_config():
    """An agent with domain-specific edge types must be able to predict them.

    Hardcoding DEFAULT_EDGE_TYPES would mark a legitimate domain edge as
    unfalsifiable on every non-default deployment.
    """
    pool = _Pool(fetch_map={"DISTINCT edge_type": [
        {"edge_type": "causes"}, {"edge_type": "metabolises_to"},
    ]})
    vocab = await live_edge_vocabulary(pool)
    assert vocab == {"causes", "metabolises_to"}
    assert "metabolises_to" not in config.DEFAULT_EDGE_TYPES  # domain-specific


@pytest.mark.asyncio
async def test_vocabulary_failure_is_empty_not_raised():
    assert await live_edge_vocabulary(_Pool(fail=True)) == set()


# ── unfalsifiable_predicate_rate ──

@pytest.mark.asyncio
async def test_predicate_naming_an_absent_edge_type_counts_as_unfalsifiable():
    pool = _Pool(fetch_map={
        "DISTINCT edge_type": [{"edge_type": "causes"}],
        "expected_edge_type": [
            {"et": "causes"},       # reachable
            {"et": "constrains"},   # never emitted here -> can never confirm
            {"et": "modulates"},
        ],
    })
    rate, bad, total = await unfalsifiable_predicate_rate(pool)
    assert (bad, total) == (2, 3)
    assert rate == pytest.approx(0.667, abs=1e-3)


@pytest.mark.asyncio
async def test_unfalsifiable_rate_is_none_when_unanswerable():
    """No edges at all -> no vocabulary -> the question cannot be answered.

    0.0 here would read as "nothing is unfalsifiable", the opposite of the truth.
    """
    pool = _Pool(fetch_map={"DISTINCT edge_type": [], "expected_edge_type": [{"et": "x"}]})
    rate, _, _ = await unfalsifiable_predicate_rate(pool)
    assert rate is None


@pytest.mark.asyncio
async def test_case_and_whitespace_do_not_create_false_unfalsifiables():
    pool = _Pool(fetch_map={
        "DISTINCT edge_type": [{"edge_type": "causes"}],
        "expected_edge_type": [{"et": "  CAUSES "}],
    })
    rate, bad, _ = await unfalsifiable_predicate_rate(pool)
    assert (rate, bad) == (0.0, 0)


# ── self_confirmation_stats: the Phase 1 acceptance metric ──

@pytest.mark.asyncio
async def test_self_confirmation_rate_measured_structurally():
    pool = _Pool(row_map={"source_journal_id": {
        "evidence_rows": 579, "unjoined_evidence": 0, "self_derived": 536,
        "own_journal": 44, "affected_hypotheses": 179,
    }})
    out = await self_confirmation_stats(pool)
    assert out["self_confirmed_rate"] == pytest.approx(0.926, abs=1e-3)
    assert out["own_journal"] == 44          # confirmed by its OWN journal entry
    assert out["affected_hypotheses"] == 179


@pytest.mark.asyncio
async def test_missing_linkage_reports_none_not_zero():
    """Absence of the join is not evidence of purity.

    An older nmem without source_journal_id must not be reported as having 0%
    self-confirmation — that would silently pass the Phase 1 acceptance test.
    """
    out = await self_confirmation_stats(_Pool(fail=True))
    assert out["self_confirmed_rate"] is None
    assert out["self_derived"] == 0


@pytest.mark.asyncio
async def test_no_grounded_evidence_reports_none():
    pool = _Pool(row_map={"source_journal_id": {
        "evidence_rows": 0, "unjoined_evidence": 0, "self_derived": 0,
        "own_journal": 0, "affected_hypotheses": 0,
    }})
    assert (await self_confirmation_stats(pool))["self_confirmed_rate"] is None


# ── self_model_endpoint_rate: agent-agnostic by construction ──

@pytest.mark.asyncio
async def test_deployment_without_a_self_model_scores_zero():
    """The whole metric must be inert for an agent that has no self-model."""
    pool = _Pool(row_map={"node_type LIKE": {"total": 40, "self_ep": 0}})
    rate, count, total = await self_model_endpoint_rate(pool)
    assert (rate, count, total) == (0.0, 0, 40)


@pytest.mark.asyncio
async def test_self_model_endpoint_rate_counts_either_endpoint():
    pool = _Pool(row_map={"node_type LIKE": {"total": 1716, "self_ep": 1034}})
    rate, _, _ = await self_model_endpoint_rate(pool)
    assert rate == pytest.approx(0.603, abs=1e-3)


@pytest.mark.asyncio
async def test_empty_graph_reports_none_not_zero():
    pool = _Pool(row_map={"node_type LIKE": {"total": 0, "self_ep": 0}})
    rate, _, _ = await self_model_endpoint_rate(pool)
    assert rate is None


# ── classify_endpoints ──

@pytest.mark.asyncio
@pytest.mark.parametrize("rows,expected", [
    ([{"id": 1, "node_type": "self_coverage"}, {"id": 3, "node_type": "entity"}], "self_model"),
    ([{"id": 1, "node_type": "entity"}, {"id": 3, "node_type": "concept"}], "domain"),
    ([], None),
])
async def test_classify_endpoints(rows, expected):
    pool = _Pool(fetch_map={"node_type FROM symbol_nodes": rows})
    assert await classify_endpoints(pool, [1, 2, 3]) == expected


@pytest.mark.asyncio
async def test_one_unresolvable_endpoint_is_unknown_not_domain():
    """'domain' is a positive claim about BOTH endpoints.

    If one endpoint is archived or deleted we cannot rule out that it was a
    self_* node. Calling that 'domain' would understate self-model
    contamination — biasing the metric Phase 4 is judged by, in the
    flattering direction.
    """
    pool = _Pool(fetch_map={"node_type FROM symbol_nodes": [
        {"id": 1, "node_type": "entity"},          # endpoint 3 did not resolve
    ]})
    assert await classify_endpoints(pool, [1, 2, 3]) is None


@pytest.mark.asyncio
async def test_single_node_path_needs_only_one_resolved_endpoint():
    """A 1-node path has first == last, so one row IS both endpoints."""
    pool = _Pool(fetch_map={"node_type FROM symbol_nodes": [
        {"id": 5, "node_type": "entity"},
    ]})
    assert await classify_endpoints(pool, [5]) == "domain"


@pytest.mark.asyncio
async def test_classify_endpoints_handles_empty_and_malformed_paths():
    pool = _Pool(fetch_map={"node_type FROM symbol_nodes": [
        {"id": 1, "node_type": "entity"}]})
    assert await classify_endpoints(pool, []) is None
    assert await classify_endpoints(pool, "not json") is None


# ── record_verdict: write-only observability, committed state only ──

@pytest.mark.asyncio
async def test_record_verdict_reads_committed_state_not_a_caller_row():
    """The ledger must agree with the table it summarises.

    The first cut accepted the pre-UPDATE row the grounding loop already had
    in hand, which recorded evidence_confirming=0 for any hypothesis that
    accumulated evidence and grounded inside one cycle.
    """
    pool = _Pool()
    assert await record_verdict(pool, 7, "grounded") is True
    sql, args = pool.executed[0]
    # One set-based INSERT ... SELECT that re-reads the row:
    assert "INSERT INTO symbol_hypothesis_verdicts" in sql
    assert "FROM symbol_hypotheses h" in sql
    assert "ON CONFLICT (hypothesis_id, verdict) DO NOTHING" in sql
    assert args == ([7], "grounded")


@pytest.mark.asyncio
async def test_verdict_write_only_ledgers_rows_that_hold_that_verdict():
    """Supersession passes every competes_with id, but the preceding UPDATE
    only moves rows that were still speculative. Trusting the caller's list
    would invent 'superseded' verdicts for already-grounded competitors."""
    pool = _Pool()
    await record_verdicts_bulk(pool, [10, 20, 30], "superseded")
    sql, _ = pool.executed[0]
    assert "AND h.status = $2" in sql


@pytest.mark.asyncio
async def test_null_path_nodes_is_not_recorded_as_domain():
    """jsonb_array_length(NULL) < 1 is NULL, not TRUE.

    Without an explicit NULL guard the CASE falls through to ELSE 'domain',
    making an unclassifiable hypothesis look like a domain one.
    """
    pool = _Pool()
    await record_verdicts_bulk(pool, [1], "grounded")
    sql, _ = pool.executed[0]
    assert "h.path_nodes IS NULL THEN NULL" in sql
    assert "jsonb_typeof(h.path_nodes) <> 'array' THEN NULL" in sql


@pytest.mark.asyncio
async def test_record_verdict_never_raises_into_the_grounding_pass():
    """A lost metric is strictly better than a broken grounding transition."""
    assert await record_verdict(_Pool(fail=True), 7, "disputed") is False
    assert await record_verdicts_bulk(_Pool(fail=True), [1, 2], "grounded") == 0


@pytest.mark.asyncio
async def test_empty_id_list_writes_nothing():
    pool = _Pool()
    assert await record_verdicts_bulk(pool, [], "grounded") == 0
    assert pool.executed == []


# ── the choke point: every terminal transition must be ledgered ──

@pytest.mark.asyncio
async def test_all_terminal_transitions_are_ledgered_at_the_choke_point():
    """Instrumenting auto_ground's two call sites missed the host-driven
    verdicts (SymbolGraph.confirm_hypothesis / refute_hypothesis), which on a
    host-adjudicated deployment are the ONLY source of `disputed`. A ledger
    blind to them reports a confident refutation_rate of 0.0.
    """
    from nmem_sym.hypothesis import TERMINAL_VERDICTS, update_hypothesis_status

    for verdict in sorted(TERMINAL_VERDICTS):
        pool = _Pool()
        await update_hypothesis_status(pool, 42, verdict)
        inserts = [s for s, _ in pool.executed
                   if "symbol_hypothesis_verdicts" in s]
        assert inserts, f"{verdict} transition was not ledgered"


@pytest.mark.asyncio
async def test_non_terminal_transition_is_not_ledgered():
    """'archived' and 'speculative' are not verdicts and must not pad the
    denominator of a belief-revision rate."""
    from nmem_sym.hypothesis import update_hypothesis_status

    for status in ("archived", "speculative"):
        pool = _Pool()
        await update_hypothesis_status(pool, 42, status)
        assert not [s for s, _ in pool.executed
                    if "symbol_hypothesis_verdicts" in s], status


@pytest.mark.asyncio
async def test_ledger_failure_does_not_break_the_status_transition():
    """The UPDATE is cognition; the ledger is not. The former must win."""
    from nmem_sym.hypothesis import update_hypothesis_status

    class _UpdateOkLedgerBroken(_Pool):
        async def execute(self, sql, *args):
            if "symbol_hypothesis_verdicts" in sql:
                raise RuntimeError("relation does not exist")
            self.executed.append((sql, args))
            return "UPDATE 1"

    pool = _UpdateOkLedgerBroken()
    await update_hypothesis_status(pool, 42, "grounded")   # must not raise
    assert any("UPDATE symbol_hypotheses" in s for s, _ in pool.executed)


# ── ledger_rates: retention-neutral, honest below sample ──

@pytest.mark.asyncio
async def test_ledger_rates_none_below_minimum_sample():
    """20 grounded / 0 disputed must NOT report 1.000.

    This is the exact number that read as "perfect belief revision" on a loop
    that had never revised a belief.
    """
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 19, "disputed": 0, "unfalsified": 0, "superseded": 0,
        "ledger_rows": 19, "self_confirmed": 0, "self_known": 0}})
    out = await ledger_rates(pool)
    assert out["ledger_resolved"] == 19
    assert out["ledger_hit_rate"] is None
    assert out["ledger_refutation_rate"] is None


@pytest.mark.asyncio
async def test_ledger_rates_reported_at_sample():
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 15, "disputed": 5, "unfalsified": 3, "superseded": 0,
        "ledger_rows": 23, "self_confirmed": 2, "self_known": 20}})
    out = await ledger_rates(pool)
    assert out["ledger_resolved"] == 20
    assert out["ledger_hit_rate"] == pytest.approx(0.75)
    assert out["ledger_refutation_rate"] == pytest.approx(0.25)
    assert out["ledger_unfalsified"] == 3


@pytest.mark.asyncio
async def test_ledger_hit_rate_suppressed_when_nothing_was_ever_refuted():
    """A sample floor is not enough: 25/0 clears it and reads as perfect.

    Belief revision that has only ever gone one way is not a rate. The
    refutation_rate stays visible because a zero there is the finding.
    """
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 25, "disputed": 0, "unfalsified": 0, "superseded": 0,
        "ledger_rows": 25, "self_confirmed": 0, "self_known": 0}})
    out = await ledger_rates(pool)
    assert out["ledger_resolved"] == 25
    assert out["ledger_hit_rate"] is None
    assert out["ledger_refutation_rate"] == 0.0


@pytest.mark.asyncio
async def test_ledger_rates_absent_table_degrades_quietly():
    out = await ledger_rates(_Pool(fail=True))
    assert out["ledger_hit_rate"] is None and out["ledger_resolved"] == 0


# ── Robustness: observability must never raise into the caller ──

class _WrongShapePool:
    """Returns rows that are real, but not the columns the helper expects.

    This is not a contrived case: it is what a caller-supplied fake, a schema
    drift, or a partially-applied migration looks like. The first cut of these
    helpers guarded only the QUERY and left the row access outside the try, so
    a shape mismatch raised straight through hypothesis_stats into
    collect_stats — turning a missing metric into a broken snapshot.
    """

    async def fetch(self, sql, *args):
        return [{"unexpected": 1}]

    async def fetchrow(self, sql, *args):
        return {"unexpected": 1}

    async def execute(self, sql, *args):
        return "INSERT 0 1"


@pytest.mark.asyncio
async def test_unexpected_row_shape_never_raises():
    pool = _WrongShapePool()
    assert await live_edge_vocabulary(pool) == set()
    assert (await unfalsifiable_predicate_rate(pool))[0] is None
    assert (await self_confirmation_stats(pool))["self_confirmed_rate"] is None
    assert (await self_model_endpoint_rate(pool))[0] is None
    assert (await ledger_rates(pool))["ledger_hit_rate"] is None
    assert await classify_endpoints(pool, [1, 2]) is None


@pytest.mark.asyncio
async def test_hypothesis_stats_survives_every_metric_failing():
    """The Phase 0 additions must not be able to break the pre-existing stats."""
    from nmem_sym.hypothesis import hypothesis_stats

    class _P:
        async def fetch(self, sql, *args):
            if "GROUP BY status" in sql:
                return [{"status": "grounded", "cnt": 3}]
            return [{"unexpected": 1}]

        async def fetchrow(self, sql, *args):
            return {"unexpected": 1}

        async def fetchval(self, sql, *args):
            return 0

    stats = await hypothesis_stats(_P())
    assert stats["total"] == 3
    assert stats["by_status"] == {"grounded": 3}
    assert stats["self_confirmed_rate"] is None
    assert stats["unfalsifiable_rate"] is None


# ── Review round 2: the ledger's own honesty ──

@pytest.mark.asyncio
async def test_reversal_is_not_double_counted():
    """A hypothesis can go disputed -> superseded (bridge's reconcile path does
    exactly this). The ledger is keyed (hypothesis_id, verdict) so BOTH rows
    survive — counting rows would add that hypothesis to the denominator twice
    and pull ledger_hit_rate upward, reintroducing the bias the ledger exists
    to remove. Rates must collapse to each hypothesis's LATEST verdict.
    """
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        # 30 distinct hypotheses by latest verdict, but 34 ledger rows:
        # 4 hypotheses were revised.
        "grounded": 18, "disputed": 6, "unfalsified": 0, "superseded": 6,
        "ledger_rows": 34, "self_confirmed": 3, "self_known": 24}})
    out = await ledger_rates(pool)
    assert out["ledger_resolved"] == 24          # 18 + 6, not 34
    assert out["ledger_hit_rate"] == pytest.approx(0.75)
    assert out["ledger_reversals"] == 4          # rows - distinct verdicts
    assert out["ledger_rows"] == 34


@pytest.mark.asyncio
async def test_latest_verdict_wins_in_sql():
    """Collapsing must happen in SQL, per hypothesis, newest first."""
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 1, "disputed": 0, "unfalsified": 0, "superseded": 0,
        "ledger_rows": 1, "self_confirmed": 0, "self_known": 0}})
    await ledger_rates(pool)
    sql = pool.last_fetchrow_sql
    assert "DISTINCT ON (hypothesis_id)" in sql
    assert "ORDER BY hypothesis_id, decided_at DESC" in sql


@pytest.mark.asyncio
async def test_ledger_self_confirmed_rate_is_retention_neutral():
    """Frozen at verdict time, so retention cannot flatter the Phase-1 metric."""
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 20, "disputed": 5, "unfalsified": 0, "superseded": 0,
        "ledger_rows": 25, "self_confirmed": 23, "self_known": 25}})
    out = await ledger_rates(pool)
    assert out["ledger_self_confirmed_rate"] == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_self_confirmation_written_at_verdict_time():
    pool = _Pool()
    await record_verdicts_bulk(pool, [1], "grounded")
    sql, _ = pool.executed[0]
    assert "self_confirmed" in sql and "self_confirmed_own" in sql
    # NULL, not FALSE, when the linkage cannot be resolved: absence of the
    # join is not evidence of purity.
    assert "WHEN COUNT(*) = 0 THEN NULL" in sql


@pytest.mark.asyncio
async def test_bulk_writer_reports_rows_inserted_not_ids_offered():
    """The status filter and ON CONFLICT both legitimately write nothing.
    Reporting success for a no-op write is the same class of dishonesty as a
    fabricated rate."""
    class _NoRows(_Pool):
        async def execute(self, sql, *args):
            self.executed.append((sql, args))
            return "INSERT 0 0"

    assert await record_verdicts_bulk(_NoRows(), [1, 2, 3], "grounded") == 0
    assert await record_verdict(_NoRows(), 1, "grounded") is False

    class _TwoRows(_Pool):
        async def execute(self, sql, *args):
            self.executed.append((sql, args))
            return "INSERT 0 2"

    assert await record_verdicts_bulk(_TwoRows(), [1, 2, 3], "grounded") == 2


@pytest.mark.asyncio
async def test_malformed_id_list_cannot_raise_into_the_caller():
    """competes_with is caller-supplied JSONB; a bad element must not strip the
    protection supersede_competitors' own UPDATE has."""
    pool = _Pool()
    assert await record_verdicts_bulk(pool, ["not-an-int"], "superseded") == 0
    assert await record_verdicts_bulk(pool, [None], "superseded") == 0


@pytest.mark.asyncio
async def test_vocabulary_comparison_is_case_insensitive_on_both_sides():
    """The predicate side is .strip().lower()'d. If the vocabulary were raw, a
    MixedCase edge type would make every testable predicate for it count as
    unfalsifiable."""
    pool = _Pool(fetch_map={
        "DISTINCT edge_type": [{"edge_type": "Metabolises_To"}],
        "expected_edge_type": [{"et": "metabolises_to"}],
    })
    assert await live_edge_vocabulary(pool) == {"metabolises_to"}
    rate, bad, total = await unfalsifiable_predicate_rate(pool)
    assert (rate, bad, total) == (0.0, 0, 1)


@pytest.mark.asyncio
async def test_unjoined_evidence_is_reported():
    """The inner LTM join drops unresolvable evidence ids silently, shrinking
    the denominator. Surface the gap so the rate stays interpretable."""
    pool = _Pool(row_map={"source_journal_id": {
        "evidence_rows": 500, "unjoined_evidence": 79, "self_derived": 400,
        "own_journal": 10, "affected_hypotheses": 120,
    }})
    out = await self_confirmation_stats(pool)
    assert out["unjoined_evidence"] == 79
    assert out["self_confirmed_rate"] == pytest.approx(0.8)
