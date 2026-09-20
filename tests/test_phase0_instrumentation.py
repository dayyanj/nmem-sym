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
        "evidence_rows": 579, "self_derived": 536,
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
        "evidence_rows": 0, "self_derived": 0, "own_journal": 0,
        "affected_hypotheses": 0,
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
@pytest.mark.parametrize("types,expected", [
    ([{"node_type": "self_coverage"}, {"node_type": "entity"}], "self_model"),
    ([{"node_type": "entity"}, {"node_type": "concept"}], "domain"),
    ([], None),
])
async def test_classify_endpoints(types, expected):
    pool = _Pool(fetch_map={"node_type FROM symbol_nodes": types})
    assert await classify_endpoints(pool, [1, 2, 3]) == expected


@pytest.mark.asyncio
async def test_classify_endpoints_handles_empty_and_malformed_paths():
    pool = _Pool(fetch_map={"node_type FROM symbol_nodes": [{"node_type": "entity"}]})
    assert await classify_endpoints(pool, []) is None
    assert await classify_endpoints(pool, "not json") is None


# ── record_verdict: write-only observability ──

@pytest.mark.asyncio
async def test_record_verdict_writes_idempotently():
    row = {"id": 7, "hypothesis_type": "path_bridge", "surprise_level": "moderate",
           "path_nodes": [1, 2], "evidence_confirming": 3, "evidence_refuting": 0}
    pool = _Pool(fetch_map={"node_type FROM symbol_nodes": [{"node_type": "entity"}]})
    assert await record_verdict(pool, 7, "grounded", row=row) is True
    sql, args = pool.executed[0]
    assert "ON CONFLICT (hypothesis_id, verdict) DO NOTHING" in sql
    assert args[0] == 7 and args[2] == "grounded"
    assert args[6] == "domain"           # endpoint_class


@pytest.mark.asyncio
async def test_record_verdict_never_raises_into_the_grounding_pass():
    """A lost metric is strictly better than a broken grounding transition."""
    row = {"id": 7, "hypothesis_type": "path_bridge", "surprise_level": None,
           "path_nodes": [1, 2], "evidence_confirming": 0, "evidence_refuting": 3}
    assert await record_verdict(_Pool(fail=True), 7, "disputed", row=row) is False


# ── ledger_rates: retention-neutral, honest below sample ──

@pytest.mark.asyncio
async def test_ledger_rates_none_below_minimum_sample():
    """20 grounded / 0 disputed must NOT report 1.000.

    This is the exact number that read as "perfect belief revision" on a loop
    that had never revised a belief.
    """
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 19, "disputed": 0, "unfalsified": 0}})
    out = await ledger_rates(pool)
    assert out["ledger_resolved"] == 19
    assert out["ledger_hit_rate"] is None
    assert out["ledger_refutation_rate"] is None


@pytest.mark.asyncio
async def test_ledger_rates_reported_at_sample():
    pool = _Pool(row_map={"symbol_hypothesis_verdicts": {
        "grounded": 15, "disputed": 5, "unfalsified": 3}})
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
        "grounded": 25, "disputed": 0, "unfalsified": 0}})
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
