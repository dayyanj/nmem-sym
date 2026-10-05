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
    # None, not set(): "the graph has no edges" and "I could not ask" are
    # different facts.
    assert await live_edge_vocabulary(_Pool(fail=True)) is None
    assert await live_edge_vocabulary(_Pool(fetch_map={"DISTINCT edge_type": []})) == set()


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
    rate, bad, total, _unavail = await unfalsifiable_predicate_rate(pool)
    assert (bad, total) == (2, 3)
    assert rate == pytest.approx(0.667, abs=1e-3)


@pytest.mark.asyncio
async def test_unfalsifiable_rate_is_none_when_unanswerable():
    """No edges at all -> no vocabulary -> the question cannot be answered.

    0.0 here would read as "nothing is unfalsifiable", the opposite of the truth.
    """
    pool = _Pool(fetch_map={"DISTINCT edge_type": [], "expected_edge_type": [{"et": "x"}]})
    rate, bad, total, unavailable = await unfalsifiable_predicate_rate(pool)
    assert rate is None
    # Counts are None too: "0 unmatchable" asserts an answer we do not have.
    assert (bad, total) == (None, None)
    # ...and an edgeless graph is NOT an outage: we asked and got an answer.
    assert unavailable is False


@pytest.mark.asyncio
async def test_case_and_whitespace_do_not_create_false_unfalsifiables():
    pool = _Pool(fetch_map={
        "DISTINCT edge_type": [{"edge_type": "causes"}],
        "expected_edge_type": [{"et": "  CAUSES "}],
    })
    rate, bad, _, _ = await unfalsifiable_predicate_rate(pool)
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


# ── self_model_endpoint_rate: agent_agnostic by construction ──

@pytest.mark.asyncio
async def test_deployment_without_a_self_model_scores_zero():
    """The whole metric must be inert for an agent that has no self-model."""
    pool = _Pool(row_map={"node_type LIKE": {
        "total": 40, "self_ep": 0, "unresolvable": 0, "unclassifiable": 0}})
    rate, count, total, unresolvable = await self_model_endpoint_rate(pool)
    assert (rate, count, total, unresolvable) == (0.0, 0, 40, 0)


@pytest.mark.asyncio
async def test_self_model_endpoint_rate_counts_either_endpoint():
    pool = _Pool(row_map={"node_type LIKE": {
        "total": 1716, "self_ep": 1034, "unresolvable": 0, "unclassifiable": 0}})
    rate, _, total, _ = await self_model_endpoint_rate(pool)
    assert rate == pytest.approx(0.603, abs=1e-3)
    assert total == 1716          # the denominator is auditable


@pytest.mark.asyncio
async def test_empty_graph_reports_none_not_zero():
    pool = _Pool(row_map={"node_type LIKE": {
        "total": 0, "self_ep": 0, "unresolvable": 0, "unclassifiable": 0}})
    rate, count, total, _ = await self_model_endpoint_rate(pool)
    assert rate is None
    # The read SUCCEEDED and found nothing, so 0 counts are real here...
    assert (count, total) == (0, 0)


@pytest.mark.asyncio
async def test_endpoint_rate_outage_reports_none_counts_not_zero():
    """...whereas a FAILED read must not claim "0 of 0"."""
    rate, count, total, unresolvable = await self_model_endpoint_rate(_Pool(fail=True))
    assert (rate, count, total, unresolvable) == (None, None, None, None)


@pytest.mark.asyncio
async def test_unresolvable_endpoints_leave_the_denominator():
    """A row the ledger records as endpoint_class=NULL must not be counted as
    "not self-model" here — that diverged from the ledger and biased the rate
    DOWN, understating self-model contamination."""
    pool = _Pool(row_map={"node_type LIKE": {
        "total": 8, "self_ep": 4, "unresolvable": 2, "unclassifiable": 0}})
    rate, count, total, unresolvable = await self_model_endpoint_rate(pool)
    assert (rate, count, total, unresolvable) == (0.5, 4, 8, 2)


# ── endpoint classification ──
#
# The rule lives ONLY in the CASE expression inside record_verdicts_bulk. A
# readable Python twin existed briefly and was deleted: it drifted out of use
# the moment the SQL became authoritative, which is the duplicate-logic trap
# this slice removed from collect_stats. Assert the SQL encodes the rule.

@pytest.mark.asyncio
async def test_endpoint_classification_rule_is_single_sourced():
    pool = _Pool()
    await record_verdicts_bulk(pool, [1], "grounded")
    sql, _ = pool.executed[0]
    # self_* on either endpoint wins
    assert "n.node_type LIKE 'self%'" in sql
    # 'domain' is a positive claim about BOTH endpoints: if either fails to
    # resolve the answer is unknown, never 'domain'. Understating self-model
    # contamination would flatter the metric Phase 4 is judged by.
    assert "COUNT(DISTINCT n.id)" in sql
    assert "h.path_nodes IS NULL THEN NULL" in sql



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
        "ledger_rows": 19, "nongradable": 0}})
    out = await ledger_rates(pool)
    assert out["ledger_resolved"] == 19
    assert out["ledger_hit_rate"] is None
    assert out["ledger_refutation_rate"] is None


@pytest.mark.asyncio
async def test_ledger_rates_reported_at_sample():
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 15, "disputed": 5, "unfalsified": 3, "superseded": 0,
        "ledger_rows": 23, "nongradable": 0}})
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
        "ledger_rows": 25, "nongradable": 0}})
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
    assert await live_edge_vocabulary(pool) is None
    assert (await unfalsifiable_predicate_rate(pool))[0] is None
    assert (await unfalsifiable_predicate_rate(pool))[3] is True  # outage
    assert (await self_confirmation_stats(pool))["self_confirmed_rate"] is None
    assert (await self_model_endpoint_rate(pool))[0] is None
    # An outage is distinguishable from an empty result everywhere.
    assert (await self_confirmation_stats(pool))["unavailable"] is True
    assert (await ledger_rates(pool))["ledger_hit_rate"] is None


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
        "ledger_rows": 34, "nongradable": 0}})
    out = await ledger_rates(pool)
    assert out["ledger_resolved"] == 24          # 18 + 6, not 34
    assert out["ledger_hit_rate"] == pytest.approx(0.75)
    assert out["ledger_reversals"] == 4          # rows - distinct verdicts
    assert out["ledger_rows"] == 34


@pytest.mark.asyncio
async def test_collapse_ranks_by_precedence_not_recency():
    """Collapsing must happen in SQL, per hypothesis, newest first."""
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 1, "disputed": 0, "unfalsified": 0, "superseded": 0,
        "ledger_rows": 1, "nongradable": 0}})
    await ledger_rates(pool)
    sql = pool.last_fetchrow_sql
    assert "DISTINCT ON (hypothesis_id)" in sql
    # PRECEDENCE, not recency. Recency looks natural and is wrong: a
    # disputed -> superseded reversal (bridge's reconcile path does exactly
    # this) would erase the disputed row, pulling hit_rate UP and
    # refutation_rate DOWN — the same flattering direction the collapse was
    # added to remove.
    assert "WHEN 'disputed'    THEN 1" in sql
    assert sql.index("WHEN 'disputed'") < sql.index("WHEN 'grounded'")
    assert sql.index("WHEN 'grounded'") < sql.index("WHEN 'superseded'")


@pytest.mark.asyncio
async def test_ledger_write_touches_only_sym_tables():
    """The ledger must work where nmem is NOT co-located.

    A write-time self-confirmation implementation was reverted for exactly
    this: joining nmem_long_term_memory on the write path made every ledger
    write raise on such a deployment, get swallowed as observability, and
    leave the ledger permanently empty — total blindness traded for a slow,
    documented bias.
    """
    pool = _Pool()
    await record_verdicts_bulk(pool, [1], "grounded")
    sql, _ = pool.executed[0]
    assert "nmem_long_term_memory" not in sql
    assert "symbol_hypotheses" in sql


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
async def test_vocabulary_mirrors_the_watchers_case_sensitivity():
    """This metric must model what the WATCHER can match, not what looks tidy."""
    pool = _Pool(fetch_map={
        "DISTINCT edge_type": [{"edge_type": "Metabolises_To"}],
        "expected_edge_type": [{"et": "metabolises_to"}],
    })
    # The vocabulary is RAW because the watcher is case-SENSITIVE:
    # _check_edge_appearance binds the lowercased predicate and matches
    # `e.edge_type = ANY(...)`. So a 'Metabolises_To' edge genuinely cannot
    # satisfy a 'metabolises_to' predicate, and calling that falsifiable would
    # understate unfalsifiability — the flattering direction.
    assert await live_edge_vocabulary(pool) == {"Metabolises_To"}
    rate, bad, total, _unavail = await unfalsifiable_predicate_rate(pool)
    assert (rate, bad, total) == (1.0, 1, 1)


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


@pytest.mark.asyncio
async def test_ledger_unavailable_is_not_cleared_before_the_row_is_read():
    """The asymmetry fixed in self_confirmation_stats and missed here.

    Clearing the flag first meant a mid-read failure returned
    ledger_unavailable=False beside all-zero counts — asserting the ledger was
    healthy when the read had failed halfway. Exactly the "outage looks like
    empty" shape this slice exists to eliminate.
    """
    out = await ledger_rates(_WrongShapePool())
    assert out["ledger_unavailable"] is True
    assert out["ledger_hit_rate"] is None


@pytest.mark.asyncio
async def test_absent_expected_edge_type_is_not_counted_unmatchable():
    """The watcher falls back to CAUSAL_EDGE_TYPES when the predicate omits the
    type, so an absent value is matchable — counting it inflated the rate."""
    pool = _Pool(fetch_map={
        "DISTINCT edge_type": [{"edge_type": "causes"}],
        "expected_edge_type": [{"et": None}, {"et": "  "}, {"et": "constrains"}],
    })
    rate, bad, total, _ = await unfalsifiable_predicate_rate(pool)
    assert (bad, total) == (1, 3)          # only 'constrains' is unreachable
    assert rate == pytest.approx(0.333, abs=1e-3)
