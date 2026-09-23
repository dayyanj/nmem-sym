"""Evidence-layer integrity — T009 / T010 / T011.

The grounding machinery decides what counts as confirming/refuting evidence for a
speculative hypothesis. Three defects corrupted that decision:

  T009 — a stored hypothesis is dual-written into the journal (entry_type
    'hypothesis') and consolidated back into LTM, so a speculation came back as
    its own "confirmation". Measured live on Michelle: 325/686 (47%) of
    provenanced LTM rows were self-authored. Every LTM evidence fetch (LLM-judge
    candidates, embedding tier, refute search, fuzzy fallback) and the
    edge-appearance source count must exclude self-authored rows.
  T010 — an exact-type edge is a SINGLE row (unique index), so counting edge
    IDs topped out at 1 and never reached the N=3 threshold. Count the distinct
    INDEPENDENT source observations attesting the edge instead.
  T011 — a targeted evidence annotation (observe_hypothesis_evidence tags
    metadata.hypothesis_id) refuted any topically-similar hypothesis, not just
    its named one. Foreign annotations are now skipped entirely.

All DB-free: FakePools capture SQL and return canned rows.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from nmem_sym import config, hypothesis


def _embedder():
    e = MagicMock()
    e.embed = MagicMock(return_value=[0.1] * 384)
    return e


class LtmPool:
    """Returns `ltm_matches` for any nmem_long_term_memory fetch; records SQL."""

    def __init__(self, ltm_matches=None):
        self.ltm_matches = ltm_matches or []
        self.fetch_calls: list[tuple[str, tuple]] = []

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        if "FROM nmem_long_term_memory" in sql:
            return self.ltm_matches
        return []

    async def execute(self, sql, *args):
        return None


def _obs_predicate():
    return {
        "kind": "ltm_observation",
        "watch_for": "metformin lowers glucose",
        "ltm_query_hint": "metformin glucose",
        "polarity": "confirms",
    }


# ── T009: self-authored exclusion is present/absent per the flag ──────────────


class TestSelfAuthoredExclusion:

    @pytest.mark.asyncio
    async def test_all_ltm_fetches_exclude_self_authored_by_default(self, monkeypatch):
        """Default-on: every LTM evidence fetch carries the provenance exclusion."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = LtmPool(ltm_matches=[])
        row = {"id": 42, "description": "metformin lowers glucose",
               "created_at": "2026-06-01"}
        # predicate carries a refute_when so the tier-3 refute fetch also runs
        pred = {**_obs_predicate(), "refute_when": "metformin raised glucose"}
        await hypothesis._check_ltm_observation(
            pool, _embedder(), row, pred, 0.6, "confirms", set(), llm_ctx=None)

        ltm_sqls = [c[0] for c in pool.fetch_calls if "nmem_long_term_memory" in c[0]]
        assert ltm_sqls, "must query LTM"
        for sql in ltm_sqls:
            assert "nmem_journal_entries" in sql and "entry_type = 'hypothesis'" in sql, (
                "each LTM evidence fetch must exclude self-authored hypothesis rows")

    @pytest.mark.asyncio
    async def test_fuzzy_fallback_excludes_self_authored(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = LtmPool(ltm_matches=[])
        row = {"id": 42, "description": "metformin lowers glucose",
               "created_at": "2026-06-01"}
        await hypothesis._check_via_fuzzy_fallback(pool, _embedder(), row, 0.6, set())
        sql = [c[0] for c in pool.fetch_calls if "nmem_long_term_memory" in c[0]][0]
        assert "nmem_journal_entries" in sql and "entry_type = 'hypothesis'" in sql

    @pytest.mark.asyncio
    async def test_flag_off_restores_prior_sql(self, monkeypatch):
        """Disabled → the exclusion vanishes (byte-identical pre-T009 SQL)."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        pool = LtmPool(ltm_matches=[])
        row = {"id": 42, "description": "metformin lowers glucose",
               "created_at": "2026-06-01"}
        pred = {**_obs_predicate(), "refute_when": "metformin raised glucose"}
        await hypothesis._check_ltm_observation(
            pool, _embedder(), row, pred, 0.6, "confirms", set(), llm_ctx=None)
        await hypothesis._check_via_fuzzy_fallback(pool, _embedder(), row, 0.6, set())
        for sql in [c[0] for c in pool.fetch_calls if "nmem_long_term_memory" in c[0]]:
            assert "nmem_journal_entries" not in sql

    @pytest.mark.asyncio
    async def test_independent_source_ids_empty_input_no_query(self, monkeypatch):
        pool = LtmPool()
        out = await hypothesis._independent_source_ids(pool, set(), "2026-01-01")
        assert out == set()
        assert pool.fetch_calls == [], "empty input must not query LTM"

    @pytest.mark.asyncio
    async def test_independent_source_ids_disabled_still_date_gates(self, monkeypatch):
        """Flag off drops the self-authored clause but the date cutoff — the
        grounding contract — ALWAYS applies (codex round 4)."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)

        class _P:
            def __init__(self): self.fetch_calls = []
            async def fetch(self, sql, *args):
                self.fetch_calls.append((sql, args))
                return [{"id": i} for i in args[0]]
        pool = _P()
        out = await hypothesis._independent_source_ids(pool, {700, 701}, "2026-01-01")
        assert out == {700, 701}
        sql, args = pool.fetch_calls[0]
        assert "l.created_at > $2" in sql and args[1] == "2026-01-01"
        assert "nmem_journal_entries" not in sql  # self-authored clause dropped

    @pytest.mark.asyncio
    async def test_independent_source_ids_filters(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)

        class _P:
            def __init__(self): self.fetch_calls = []
            async def fetch(self, sql, *args):
                self.fetch_calls.append((sql, args))
                # emulate: 701 is self-authored → excluded by the NOT EXISTS
                return [{"id": i} for i in args[0] if i != 701]
        pool = _P()
        out = await hypothesis._independent_source_ids(pool, {700, 701, 702}, "2026-01-01")
        assert out == {700, 702}
        sql = pool.fetch_calls[0][0]
        assert "nmem_journal_entries" in sql and "l.created_at > $2" in sql


# ── T011: foreign annotations don't bleed ─────────────────────────────────────


class TestForeignAnnotationScoping:

    @pytest.mark.asyncio
    async def test_foreign_exclusion_is_pre_limit_in_sql(self, monkeypatch):
        """Codex round 2: foreign annotations must be excluded in SQL BEFORE the
        LIMIT — a Python post-filter lets a burst of high-similarity foreign
        annotations fill the top-K and starve real evidence below the cutoff."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        pool = LtmPool(ltm_matches=[])
        row = {"id": 42, "description": "claim", "created_at": "2026-06-01"}
        pred = {**_obs_predicate(), "refute_when": "counterclaim"}
        await hypothesis._check_ltm_observation(
            pool, _embedder(), row, pred, 0.6, "confirms", set(), llm_ctx=None)
        await hypothesis._check_via_fuzzy_fallback(pool, _embedder(), row, 0.6, set())
        ltm_calls = [c for c in pool.fetch_calls if "nmem_long_term_memory" in c[0]]
        assert ltm_calls
        for sql, args in ltm_calls:
            assert "metadata->>'hypothesis_id'" in sql, (
                "each fetch must exclude foreign annotations before the LIMIT")
            assert sql.index("hypothesis_id'") < sql.index("LIMIT"), (
                "the ownership filter must precede the LIMIT")
            # Codex round 3 (P1): the hypothesis-id param is bound as ::text, so
            # it MUST be passed as a str — asyncpg raises "expected str, got int"
            # otherwise, breaking every grounding query. Verified live on PG16.
            assert isinstance(args[-1], str), (
                "hypothesis-id bind must be str to match the ::text cast")

    def test_annotation_is_foreign_helper(self):
        assert hypothesis._annotation_is_foreign({"hypothesis_id": 999}, 42) is True
        assert hypothesis._annotation_is_foreign({"hypothesis_id": 42}, 42) is False
        assert hypothesis._annotation_is_foreign({"supports": False}, 42) is False  # untagged
        assert hypothesis._annotation_is_foreign(None, 42) is False
        assert hypothesis._annotation_is_foreign('{"hypothesis_id": 7}', 42) is True  # json str

    @pytest.mark.asyncio
    async def test_foreign_refutation_does_not_bleed(self, monkeypatch):
        """A supports=False annotation for hypothesis 999 must NOT refute 42 —
        and must not count as confirming it either (skipped entirely)."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        pool = LtmPool(ltm_matches=[
            {"id": 700, "content": "x", "metadata": {"hypothesis_id": 999,
                                                     "supports": False}},
        ])
        row = {"id": 42, "description": "d", "created_at": "2026-06-01"}
        conf, refu, ids = await hypothesis._check_ltm_observation(
            pool, _embedder(), row, _obs_predicate(), 0.6, "confirms", set(),
            llm_ctx=None)
        assert (conf, refu, ids) == (0, 0, [])

    @pytest.mark.asyncio
    async def test_own_refutation_still_counts(self, monkeypatch):
        """supports=False annotation for THIS hypothesis (42) still refutes it."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        pool = LtmPool(ltm_matches=[
            {"id": 701, "content": "x", "metadata": {"hypothesis_id": 42,
                                                     "supports": False}},
        ])
        row = {"id": 42, "description": "d", "created_at": "2026-06-01"}
        conf, refu, ids = await hypothesis._check_ltm_observation(
            pool, _embedder(), row, _obs_predicate(), 0.6, "confirms", set(),
            llm_ctx=None)
        assert refu == 1 and ids == [701]

    @pytest.mark.asyncio
    async def test_untagged_observation_confirms(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        pool = LtmPool(ltm_matches=[{"id": 702, "content": "x", "metadata": None}])
        row = {"id": 42, "description": "d", "created_at": "2026-06-01"}
        conf, refu, ids = await hypothesis._check_ltm_observation(
            pool, _embedder(), row, _obs_predicate(), 0.6, "confirms", set(),
            llm_ctx=None)
        assert conf == 1 and ids == [702]

    @pytest.mark.asyncio
    async def test_foreign_annotation_cannot_re_enter_via_refute_search(self, monkeypatch):
        """Codex four-eyes: a foreign annotation skipped by the embedding tier
        must not re-enter through the Tier-3 refute search (which selects only
        `id`) and DISPUTE this hypothesis. With a refute_when predicate and a
        foreign supports=True annotation matching both searches, the result must
        be (0, 0, []) — not (0, 1, [700])."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        pool = LtmPool(ltm_matches=[
            {"id": 700, "content": "x", "metadata": {"hypothesis_id": 999,
                                                     "supports": True}},
        ])
        row = {"id": 42, "description": "claim", "created_at": "2026-06-01"}
        pred = {**_obs_predicate(), "refute_when": "counterclaim"}
        conf, refu, ids = await hypothesis._check_ltm_observation(
            pool, _embedder(), row, pred, 0.6, "confirms", set(), llm_ctx=None)
        assert (conf, refu, ids) == (0, 0, [])


# ── T010: edge appearance counts independent source observations ──────────────


class EdgePool:
    def __init__(self, edges, independent_ids=None):
        self.edges = edges
        self.independent_ids = independent_ids  # None → echo all as independent
        self.fetch_calls: list[tuple[str, tuple]] = []

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        if "FROM symbol_edges" in sql:
            return self.edges
        if "FROM nmem_long_term_memory" in sql:
            ids = args[0]
            keep = self.independent_ids if self.independent_ids is not None else set(ids)
            return [{"id": i} for i in ids if i in keep]
        return []


def _edge_ltm_calls(pool):
    return [c for c in pool.fetch_calls if "nmem_long_term_memory" in c[0]]


def _edge(edge_id, source_ltm_ids):
    return {"id": edge_id,
            "source_ids": [{"tier": "ltm", "id": s} for s in source_ltm_ids]}


def _edge_predicate():
    return {"kind": "edge_appearance", "anchors": ["a", "b"],
            "expected_edge_type": "causes"}


class TestEdgeAppearanceSourceCount:

    @pytest.mark.asyncio
    async def test_three_sources_reach_threshold(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700, 701, 702])])
        row = {"created_at": "2026-06-01"}
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, row, _edge_predicate(), "confirms", set())
        assert c == 3 and sorted(ids) == [700, 701, 702]

    @pytest.mark.asyncio
    async def test_single_source_stays_below_threshold(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700])])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert c == 1 and ids == [700]

    @pytest.mark.asyncio
    async def test_duplicate_source_counted_once(self, monkeypatch):
        """|| concatenates source_ids without dedup; distinct sources = evidence."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700, 700, 700])])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert c == 1 and ids == [700]

    @pytest.mark.asyncio
    async def test_seen_sources_excluded(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700, 701, 702])])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", {700})
        assert c == 2 and sorted(ids) == [701, 702]

    @pytest.mark.asyncio
    async def test_self_authored_sources_dropped(self, monkeypatch):
        """A source LTM row that is itself a self-authored hypothesis (701) is
        not independent evidence for the edge."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700, 701, 702])],
                        independent_ids={700, 702})
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert c == 2 and sorted(ids) == [700, 702]

    @pytest.mark.asyncio
    async def test_no_edges_returns_zero(self, monkeypatch):
        pool = EdgePool(edges=[])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert (c, r, ids) == (0, 0, [])

    @pytest.mark.asyncio
    async def test_bare_edge_counts_appearance_with_no_id(self, monkeypatch):
        """An edge with NO source attributions (~59% of the live graph) confirms
        via its appearance — one observation, but recording NO evidence id (edge
        ids must not enter the LTM-id namespace; migration 037). It therefore
        contributes 1 per grounding sweep and is not id-deduped."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[{"id": 5, "source_ids": []}])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert (c, r, ids) == (1, 0, []), "appearance counts 1 but records no id"
        # A non-empty seen set does NOT suppress it (no id-based dedupe): the
        # appearance re-counts each sweep, so it grounds after threshold sweeps.
        c2, r2, ids2 = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", {5, 700})
        assert (c2, r2, ids2) == (1, 0, [])

    @pytest.mark.asyncio
    async def test_non_ltm_attribution_is_not_bare(self, monkeypatch):
        """An edge whose attribution is present but non-ltm (e.g. tier 'stm') is
        attributed-but-non-qualifying → 0, NOT a bare appearance."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[{"id": 9, "source_ids": [{"tier": "stm", "id": 20}]}])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert (c, r, ids) == (0, 0, [])

    @pytest.mark.asyncio
    async def test_bare_and_attributed_edges_both_count(self, monkeypatch):
        """A mixed result set (bare edge + attributed edge) counts BOTH — the
        source-based and appearance-based rules are applied per edge, not gated
        on the whole set (codex)."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700]), {"id": 2, "source_ids": []}])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert c == 2 and ids == [700], "1 independent source + 1 bare appearance"

    @pytest.mark.asyncio
    async def test_bare_not_suppressed_by_unqualified_attributed(self, monkeypatch):
        """A bare edge co-returned with an attributed-but-unqualified (stm) edge
        must still contribute its appearance (codex repro: alone (1,0,[]), but
        was wrongly (0,0,[]) alongside an stm edge)."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[{"id": 1, "source_ids": []},
                               {"id": 2, "source_ids": [{"tier": "stm", "id": 42}]}])
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert (c, r, ids) == (1, 0, [])

    @pytest.mark.asyncio
    async def test_predating_only_sources_do_not_ground(self, monkeypatch):
        """An edge whose ONLY attributions are pre-hypothesis / self-authored
        (none qualify) counts nothing — the backlog/re-extraction case must not
        instantly ground. It must NOT fall through to the bare-edge appearance."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700, 701, 702])], independent_ids=set())
        c, r, ids = await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        assert (c, r, ids) == (0, 0, [])

    @pytest.mark.asyncio
    async def test_edge_source_lookup_applies_post_hypothesis_cutoff(self, monkeypatch):
        """Codex round 4: the edge-source lookup must date-gate on the
        hypothesis created_at, so old memories under a freshly-minted edge can't
        instantly ground it."""
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", True)
        pool = EdgePool(edges=[_edge(1, [700, 701, 702])])
        await hypothesis._check_edge_appearance(
            pool, {"created_at": "2026-06-01"}, _edge_predicate(), "confirms", set())
        ltm = _edge_ltm_calls(pool)
        assert ltm, "edge path must resolve sources against LTM"
        sql, args = ltm[0]
        assert "l.created_at > $2" in sql, "source lookup must date-gate"
        assert args[1] == "2026-06-01", "hypothesis created_at is the cutoff"
