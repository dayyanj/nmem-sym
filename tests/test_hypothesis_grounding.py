"""
Acceptance tests for the 0.5.4 hypothesis grounding feedback loop.

Covers the items in docs/0.5.4-implementation-plan.md:

  A: graph.confirm_hypothesis / refute_hypothesis / observe_hypothesis_evidence
     helpers — explicit grading + LTP/LTD application + LTM-tagging.
  B: auto_ground_hypotheses scans pending hypotheses for LTM evidence
     and confirms matches above the similarity threshold.
  C: status warning rule + env-var gating.

No real LLM or DB required.
"""
import json
import importlib
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, hypothesis


# ──────────────────────────────────────────────────────────────
# Lightweight FakePool that captures every SQL call
# ──────────────────────────────────────────────────────────────


class FakePool:
    def __init__(self):
        # Stubbed responses
        self.path_edges_for: dict[int, list[int]] = {}
        self.pending_rows: list[dict] = []
        self.ltm_matches: list[dict] = []

        # Captured calls
        self.execute_calls: list[tuple[str, tuple]] = []
        self.fetch_calls: list[tuple[str, tuple]] = []
        self.fetchrow_calls: list[tuple[str, tuple]] = []
        self.ltm_inserts: list[tuple[str, tuple]] = []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        if "FROM symbol_hypotheses" in sql and "status = 'speculative'" in sql:
            return self.pending_rows
        if "FROM nmem_long_term_memory" in sql:
            return self.ltm_matches
        return []

    async def fetchrow(self, sql, *args):
        self.fetchrow_calls.append((sql, args))
        if "INSERT INTO nmem_long_term_memory" in sql:
            self.ltm_inserts.append((sql, args))
            return {"id": 12345}
        if "SELECT path_edges FROM symbol_hypotheses" in sql:
            hyp_id = args[0]
            edges = self.path_edges_for.get(hyp_id)
            return {"path_edges": edges} if edges is not None else None
        return None


# ──────────────────────────────────────────────────────────────
# Item C — config + env-var gating
# ──────────────────────────────────────────────────────────────


class TestConfigDefaults:

    def test_defaults(self, monkeypatch):
        for var in (
            "NMEM_SYM_HYPOTHESIS_AUTO_GROUND",
            "NMEM_SYM_HYPOTHESIS_GROUNDING_SIMILARITY",
            "NMEM_SYM_HYPOTHESIS_GROUNDING_MIN_AGE_HOURS",
            "NMEM_SYM_HYPOTHESIS_GROUNDING_TTL_HOURS",
        ):
            monkeypatch.delenv(var, raising=False)
        importlib.reload(config)
        assert config.settings.hypothesis_auto_ground is True
        assert config.settings.hypothesis_grounding_similarity == 0.6
        assert config.settings.hypothesis_grounding_min_age_hours == 24
        assert config.settings.hypothesis_grounding_ttl_hours == 168


# ──────────────────────────────────────────────────────────────
# Item A — confirm / refute / observe helpers
# ──────────────────────────────────────────────────────────────
# We test the helpers' SQL effects directly through SymbolGraph
# methods, mocking only what they need to read from the pool.


class _GraphSubset:
    """Tiny stand-in for SymbolGraph that exposes only the parts the
    grounding helpers use. We import the actual helpers and bind them
    to this object so we test the real code paths, not a re-implementation.
    """

    def __init__(self, pool, embedder=None):
        self.pool = pool
        self.embedder = embedder or MagicMock()

    # Bind the real helpers from SymbolGraph
    from nmem_sym.api import SymbolGraph
    confirm_hypothesis = SymbolGraph.confirm_hypothesis
    refute_hypothesis = SymbolGraph.refute_hypothesis
    observe_hypothesis_evidence = SymbolGraph.observe_hypothesis_evidence
    # 0.5.5.1: observe_hypothesis_evidence now routes through the
    # shared LTM fallback helper. Bind it too so the mem=None path
    # works in this minimal stand-in.
    _ltm_fallback_insert = SymbolGraph._ltm_fallback_insert


class TestConfirmHypothesis:

    @pytest.mark.asyncio
    async def test_confirm_updates_status_and_applies_ltp(self, monkeypatch):
        pool = FakePool()
        pool.path_edges_for[42] = [100, 101, 102]

        ltp_calls: list[list[int]] = []
        async def fake_ltp(pool_arg, edge_ids, strength=None):
            ltp_calls.append(list(edge_ids))
        # Patch the LTP function the helper imports.
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        graph = _GraphSubset(pool)
        await graph.confirm_hypothesis(42, evidence=[7, 8])

        update_calls = [c for c in pool.execute_calls
                        if "UPDATE symbol_hypotheses" in c[0]]
        assert update_calls, "confirm must UPDATE symbol_hypotheses"
        assert update_calls[0][1][0] == 42  # hypothesis_id
        assert update_calls[0][1][1] == "grounded"

        assert ltp_calls, "confirm must call apply_ltp"
        assert ltp_calls[0] == [100, 101, 102]

    @pytest.mark.asyncio
    async def test_confirm_handles_missing_path_edges(self, monkeypatch):
        """If path_edges is empty or NULL, the helper must skip LTP
        gracefully rather than crashing."""
        pool = FakePool()
        pool.path_edges_for[42] = []  # empty list

        ltp_calls = []
        async def fake_ltp(pool_arg, edge_ids, strength=None):
            ltp_calls.append(list(edge_ids))
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        graph = _GraphSubset(pool)
        await graph.confirm_hypothesis(42)
        assert ltp_calls == []  # no LTP call for empty edges


class TestRefuteHypothesis:

    @pytest.mark.asyncio
    async def test_refute_updates_status_and_applies_ltd(self, monkeypatch):
        pool = FakePool()
        pool.path_edges_for[42] = [100, 101, 102]

        ltd_calls = []
        async def fake_ltd(pool_arg, edge_ids, strength=None, **kwargs):
            ltd_calls.append(list(edge_ids))
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltd", fake_ltd)

        graph = _GraphSubset(pool)
        await graph.refute_hypothesis(42, evidence=[9])

        update_calls = [c for c in pool.execute_calls
                        if "UPDATE symbol_hypotheses" in c[0]]
        assert update_calls
        assert update_calls[0][1][1] == "disputed"
        assert ltd_calls and ltd_calls[0] == [100, 101, 102]


class TestObserveHypothesisEvidence:

    @pytest.mark.asyncio
    async def test_observe_writes_ltm_with_hypothesis_id(self, monkeypatch):
        pool = FakePool()
        embedder = MagicMock()
        # The embedder returns a plain list[float]
        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1, 0.2, 0.3])
        embedder.embed = MagicMock(return_value=encoded.tolist())
        graph = _GraphSubset(pool, embedder)

        ltm_id = await graph.observe_hypothesis_evidence(
            42, "the gravity test matched the prediction",
        )
        assert ltm_id == 12345
        assert pool.ltm_inserts, "observe must INSERT into LTM"
        sql, args = pool.ltm_inserts[0]
        # 0.5.5.1: column layout changed when observe_hypothesis_evidence
        # was routed through _ltm_fallback_insert. New INSERT shape:
        #   (agent_id, category, key, content, embedding, metadata,
        #    importance, auto_importance, salience, access_count,
        #    promoted_to_shared, source, record_type, grounding,
        #    status, version)
        # = $1..$6 from caller + $7 for record_type (rest hardcoded).
        # agent_id — the AGENT's recall identity, not a generic "nmem-sym".
        assert args[0] == config.settings.recall_agent_id
        assert args[1] == "hypothesis_evidence"  # category
        assert "42" in args[2]                  # key contains the hypothesis id
        assert args[3] == "the gravity test matched the prediction"  # content
        # metadata column ($6) must carry the hypothesis id
        metadata = json.loads(args[5])
        assert metadata["hypothesis_id"] == 42

    @pytest.mark.asyncio
    async def test_observe_uses_mem_when_provided(self):
        """When `mem` is provided, the helper must use mem.ltm.save
        rather than the raw INSERT path."""
        pool = FakePool()
        mem = MagicMock()
        mem.ltm = MagicMock()
        mem.ltm.save = AsyncMock(return_value={"id": 99999})

        graph = _GraphSubset(pool, embedder=MagicMock())
        ltm_id = await graph.observe_hypothesis_evidence(
            7, "something", mem=mem,
        )
        assert ltm_id == 99999
        assert pool.ltm_inserts == [], "must not write directly when mem provided"
        assert mem.ltm.save.call_count == 1
        kwargs = mem.ltm.save.call_args.kwargs
        assert kwargs["content"] == "something"
        assert kwargs["metadata"]["hypothesis_id"] == 7


# ──────────────────────────────────────────────────────────────
# Item B — auto_ground_hypotheses dreamstate hook
# ──────────────────────────────────────────────────────────────


class TestAutoGround:

    @pytest.mark.asyncio
    async def test_confirms_hypotheses_with_matching_ltm(self, monkeypatch):
        """0.6.0 Stage B: confirmation requires HYPOTHESIS_EVIDENCE_THRESHOLD
        (default 3) supporting LTM matches. Three matches → grounded
        transition + LTP on path edges. The legacy single-match
        behaviour from 0.5.4 no longer holds — the closed loop is
        intentionally slower per the N=3 user lock.
        """
        pool = FakePool()
        pool.pending_rows = [
            {
                "id": 42,
                "description": "metformin reduces hepatic glucose output",
                "path_edges": [100, 101],
                "path_nodes": [50, 51],
                "created_at": "2026-06-01",
                "test_predicate": None,  # forces 0.5.4 fallback path
                "evidence_confirming": 0,
                "evidence_refuting": 0,
                "hypothesis_type": "path_bridge",
            },
        ]
        # Three matches → fallback path counts them all as confirming.
        pool.ltm_matches = [
            {"id": 700, "metadata": None},
            {"id": 701, "metadata": None},
            {"id": 702, "metadata": None},
        ]

        embedder = MagicMock()
        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1] * 384)
        embedder.embed = MagicMock(return_value=encoded.tolist())

        ltp_calls = []
        async def fake_ltp(pool_arg, edge_ids, strength=None):
            ltp_calls.append(list(edge_ids))
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        assert stats.checked == 1
        assert stats.confirmed == 1
        assert stats.disputed == 0
        assert stats.accumulated_confirming == 3
        assert stats.ltp_edges_applied == 2
        # Execute calls include: evidence-count update, status='grounded' via
        # update_hypothesis_status, and the fair-rotation last_grounding_check_at
        # stamp (migration 029). Filter to the status transition specifically —
        # the rotation stamp is an UPDATE symbol_hypotheses too but carries a
        # single arg, so match on the SET clause rather than any UPDATE.
        status_updates = [c for c in pool.execute_calls
                          if "SET status = $2" in c[0]]
        assert any(u[1][1] == "grounded" for u in status_updates), (
            "status must transition to 'grounded' after threshold met"
        )
        assert ltp_calls == [[100, 101]]

    @pytest.mark.asyncio
    async def test_single_match_accumulates_without_grounding(self, monkeypatch):
        """0.6.0 Stage B: one supporting observation increments
        evidence_confirming but does NOT cross the N=3 threshold. The
        hypothesis stays speculative; the count is the closed-loop
        machinery's working memory."""
        pool = FakePool()
        pool.pending_rows = [
            {
                "id": 42,
                "description": "metformin reduces hepatic glucose output",
                "path_edges": [100],
                "path_nodes": [50, 51],
                "created_at": "2026-06-01",
                "test_predicate": None,
                "evidence_confirming": 0,
                "evidence_refuting": 0,
                "hypothesis_type": "path_bridge",
            },
        ]
        pool.ltm_matches = [{"id": 700, "metadata": None}]  # only one

        embedder = MagicMock()
        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1] * 384)
        embedder.embed = MagicMock(return_value=encoded.tolist())

        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        assert stats.checked == 1
        assert stats.confirmed == 0  # not yet — only 1 confirming evidence
        assert stats.disputed == 0
        assert stats.accumulated_confirming == 1
        # Evidence count UPDATE happened, but no status transition.
        evidence_updates = [
            c for c in pool.execute_calls
            if "evidence_confirming" in c[0]
        ]
        assert evidence_updates, "evidence count must be persisted"
        status_updates = [
            c for c in pool.execute_calls
            if "SET status = $2" in c[0]
        ]
        assert not status_updates, (
            "below threshold: status must not transition yet"
        )

    @pytest.mark.asyncio
    async def test_no_evidence_leaves_speculative(self, monkeypatch):
        """No LTM matches → hypothesis stays speculative, no LTP, count
        in skipped_no_evidence. Auto-grounder does NOT auto-refute."""
        pool = FakePool()
        pool.pending_rows = [
            {
                "id": 42,
                "description": "some hypothesis",
                "path_edges": [100],
                "path_nodes": [50, 51],
                "created_at": "2026-06-01",
                "test_predicate": None,
                "evidence_confirming": 0,
                "evidence_refuting": 0,
                "hypothesis_type": "path_bridge",
            },
        ]
        pool.ltm_matches = []  # nothing above threshold

        embedder = MagicMock()
        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1] * 384)
        embedder.embed = MagicMock(return_value=encoded.tolist())

        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        assert stats.checked == 1
        assert stats.confirmed == 0
        assert stats.skipped_no_evidence == 1
        # Critically: no status transition issued. (The row still gets a
        # last_grounding_check_at rotation stamp — an UPDATE symbol_hypotheses —
        # so match on the status SET clause specifically, not any UPDATE.)
        status_updates = [c for c in pool.execute_calls
                          if "SET status = $2" in c[0]]
        assert not status_updates, "auto-grounder must NOT auto-refute on absence"

    @pytest.mark.asyncio
    async def test_no_evidence_pass_stamps_rotation(self, monkeypatch):
        """Migration 029 anti-starvation: a no-evidence pass must still stamp
        last_grounding_check_at on EVERY row it pulled, so the next sweep (which
        orders by that column, NULLS FIRST) rotates to different rows instead of
        re-checking the same un-groundable oldest batch forever. This is the fix
        for the head-of-line blocking observed live on Michelle 2026-09-14."""
        pool = FakePool()
        pool.pending_rows = [
            {"id": 42, "description": "h1", "path_edges": [100],
             "path_nodes": [50, 51], "created_at": "2026-06-01",
             "test_predicate": None, "evidence_confirming": 0,
             "evidence_refuting": 0, "hypothesis_type": "path_bridge"},
            {"id": 43, "description": "h2", "path_edges": [101],
             "path_nodes": [52, 53], "created_at": "2026-06-01",
             "test_predicate": None, "evidence_confirming": 0,
             "evidence_refuting": 0, "hypothesis_type": "path_bridge"},
        ]
        pool.ltm_matches = []  # no evidence for anyone

        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=[0.1] * 384)

        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        assert stats.checked == 2
        assert stats.skipped_no_evidence == 2
        stamps = [c for c in pool.execute_calls
                  if "last_grounding_check_at = NOW()" in c[0]]
        assert len(stamps) == 1, "one batched rotation stamp per pass"
        # Both un-groundable rows are stamped so neither can wedge the queue head.
        assert set(stamps[0][1][0]) == {42, 43}

    @pytest.mark.asyncio
    async def test_skips_empty_description(self, monkeypatch):
        """Pending hypothesis with no description (None or empty string)
        must skip rather than crash on the encoder."""
        pool = FakePool()
        pool.pending_rows = [
            {"id": 42, "description": "", "path_edges": [100],
             "created_at": "2026-06-01"},
            {"id": 43, "description": None, "path_edges": [101],
             "created_at": "2026-06-01"},
        ]
        embedder = MagicMock()
        embedder.embed = MagicMock(side_effect=AssertionError(
            "must not be called for empty description"
        ))

        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        assert stats.checked == 2
        assert stats.confirmed == 0

    @pytest.mark.asyncio
    async def test_no_pending_returns_zero(self):
        pool = FakePool()
        pool.pending_rows = []
        stats = await hypothesis.auto_ground_hypotheses(pool, MagicMock())
        assert stats.checked == 0
        assert stats.confirmed == 0

    @pytest.mark.asyncio
    async def test_supports_false_evidence_is_excluded(self):
        """0.5.4 codex P2 regression. observe_hypothesis_evidence
        accepts a `supports=False` polarity marker for refuting
        observations. The auto-grounder MUST exclude such rows —
        embedding similarity doesn't capture negation, so without the
        filter a refuting observation would auto-confirm the
        hypothesis. The filter lives in the LTM query as a `NOT
        metadata @> '{"supports": false}'` containment check.
        """
        pool = FakePool()
        pool.pending_rows = [
            {"id": 1, "description": "metformin reduces hepatic output",
             "path_edges": [100], "path_nodes": [50, 51],
             "created_at": "2026-06-01",
             "test_predicate": None,
             "evidence_confirming": 0, "evidence_refuting": 0,
             "hypothesis_type": "path_bridge"},
        ]
        # The auto-grounder uses the LTM query result; even if the LTM
        # contained a refuting row, the query's WHERE clause would
        # filter it out (in the fallback path used when test_predicate
        # is None). We assert the filter is in the SQL that the
        # auto-grounder issues.
        pool.ltm_matches = []  # empty result == filter worked

        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1] * 384)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=encoded.tolist())

        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        assert stats.confirmed == 0

        # The actual SQL issued must include the supports-false exclusion.
        ltm_queries = [c for c in pool.fetch_calls
                       if "nmem_long_term_memory" in c[0]]
        assert ltm_queries, "auto-grounder must query LTM"
        sql = ltm_queries[0][0]
        # The defensive filter shape:
        assert "supports" in sql, (
            "auto-grounder LTM query missing the supports-polarity filter — "
            "negated observations could be auto-confirmed via embedding "
            "similarity. See codex review of 0.5.4."
        )
        assert "false" in sql or "FALSE" in sql

    def test_observe_records_supports_metadata(self):
        """The polarity marker must be persisted in LTM metadata so
        the auto-grounder's filter has something to read."""
        import asyncio

        pool = FakePool()
        embedder = MagicMock()
        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1] * 384)
        embedder.embed = MagicMock(return_value=encoded.tolist())
        graph = _GraphSubset(pool, embedder)

        # Refuting evidence — 0.5.5.1 column layout: metadata is $6 (args[5])
        asyncio.run(graph.observe_hypothesis_evidence(
            42, "metformin did NOT reduce hepatic output", supports=False,
        ))
        sql, args = pool.ltm_inserts[0]
        metadata = json.loads(args[5])
        assert metadata.get("supports") is False, (
            "supports=False must round-trip into LTM metadata so the "
            "auto-grounder can filter it out"
        )

        # Supporting evidence (default)
        asyncio.run(graph.observe_hypothesis_evidence(
            42, "metformin reduced hepatic output in trial",
        ))
        sql2, args2 = pool.ltm_inserts[1]
        metadata2 = json.loads(args2[5])
        assert metadata2.get("supports") is True

    @pytest.mark.asyncio
    async def test_row_failure_isolated(self, monkeypatch):
        """A single broken row must log and continue, not take down the
        whole grounding pass."""
        pool = FakePool()
        pool.pending_rows = [
            {"id": 1, "description": "ok", "path_edges": [100],
             "path_nodes": [50], "created_at": "2026-06-01",
             "test_predicate": None,
             "evidence_confirming": 2, "evidence_refuting": 0,
             "hypothesis_type": "path_bridge"},
            {"id": 2, "description": "ok", "path_edges": [101],
             "path_nodes": [51], "created_at": "2026-06-01",
             "test_predicate": None,
             "evidence_confirming": 2, "evidence_refuting": 0,
             "hypothesis_type": "path_bridge"},
        ]
        # One LTM match per row → 1 additional confirming evidence each.
        # With prior evidence_confirming=2, that pushes both to N=3 →
        # both attempt to ground. The first row's LTP fake_ltp raises,
        # exercising the row-failure-isolated path; the second succeeds.
        pool.ltm_matches = [{"id": 1, "metadata": None}]

        encoded = MagicMock()
        encoded.tolist = MagicMock(return_value=[0.1] * 384)
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=encoded.tolist())

        ltp_calls = []
        async def fake_ltp(pool_arg, edge_ids, strength=None):
            if edge_ids == [100]:
                raise RuntimeError("boom")
            ltp_calls.append(list(edge_ids))
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        # First row raised, second should still process
        assert stats.checked == 2
        assert ltp_calls == [[101]]


# ──────────────────────────────────────────────────────────────
# Enhancement #1/#2 — LLM-judged grounding tier
# ──────────────────────────────────────────────────────────────


class TestLLMJudgedGrounding:
    """The two-tier LLM judge on ltm_observation predicates (mirrors the
    prediction plugin). OFF by default (embedding-only, byte-identical); when
    on, casts a wide net and lets the LLM classify confirms/refutes/irrelevant,
    bounded by a per-pass budget."""

    def _pred_row(self, hid=42):
        return {
            "id": hid,
            "description": "metformin lowers fasting glucose",
            "path_edges": [100, 101],
            "path_nodes": [50, 51],
            "created_at": "2026-06-01",
            "test_predicate": {
                "kind": "ltm_observation",
                "anchors": ["metformin", "glucose"],
                "watch_for": "metformin lowers glucose",
                "polarity": "confirms",
                "ltm_query_hint": "metformin glucose",
            },
            "evidence_confirming": 0,
            "evidence_refuting": 0,
            "hypothesis_type": "path_bridge",
        }

    def _embedder(self):
        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=[0.1] * 384)
        return embedder

    @pytest.mark.asyncio
    async def test_disabled_never_calls_llm(self, monkeypatch):
        """Flag explicitly off → the judge is never invoked; embedding path runs.
        (The default is ON as of 2026-09-14, but the off-path must stay exact.)"""
        monkeypatch.setattr(config.settings, "hypothesis_grounding_llm_enabled", False)
        called = False
        async def spy(*a, **k):
            nonlocal called
            called = True
            return ([], [])
        monkeypatch.setattr(hypothesis, "_llm_judge_hypothesis_evidence", spy)

        pool = FakePool()
        pool.pending_rows = [self._pred_row()]
        pool.ltm_matches = [{"id": 700, "content": "x", "metadata": None}]
        await hypothesis.auto_ground_hypotheses(
            pool, self._embedder(),
            vllm_backends=["http://b"], vllm_model="m",
        )
        assert called is False

    @pytest.mark.asyncio
    async def test_llm_confirms_and_refutes_partitioned(self, monkeypatch):
        """Enabled → per-candidate verdicts feed evidence_confirming /
        evidence_refuting; 3 confirms crosses the threshold → grounded."""
        monkeypatch.setattr(config.settings, "hypothesis_grounding_llm_enabled", True)

        async def judge(budget, *, hypothesis, watch_for, candidates):
            # 3 confirm, 1 refute
            conf = [c["id"] for c in candidates if c["id"] != 999]
            refu = [c["id"] for c in candidates if c["id"] == 999]
            return conf, refu
        monkeypatch.setattr(hypothesis, "_llm_judge_hypothesis_evidence", judge)

        async def fake_ltp(pool_arg, edge_ids, strength=None):
            pass
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        pool = FakePool()
        pool.pending_rows = [self._pred_row()]
        pool.ltm_matches = [
            {"id": 700, "content": "lowered glucose", "metadata": None},
            {"id": 701, "content": "glucose fell", "metadata": None},
            {"id": 702, "content": "hba1c improved", "metadata": None},
            {"id": 999, "content": "no effect seen", "metadata": None},
        ]
        stats = await hypothesis.auto_ground_hypotheses(
            pool, self._embedder(),
            vllm_backends=["http://b"], vllm_model="m",
        )
        assert stats.accumulated_confirming == 3
        assert stats.accumulated_refuting == 1
        assert stats.confirmed == 1  # 3 confirms ≥ threshold, refute (1) < 3

    @pytest.mark.asyncio
    async def test_llm_failure_falls_back_to_embedding(self, monkeypatch):
        """Judge returns None (LLM error) → embedding-only path runs and still
        counts the matches as confirming."""
        monkeypatch.setattr(config.settings, "hypothesis_grounding_llm_enabled", True)
        async def judge_fail(*a, **k):
            return None
        monkeypatch.setattr(hypothesis, "_llm_judge_hypothesis_evidence", judge_fail)

        pool = FakePool()
        pool.pending_rows = [self._pred_row()]
        pool.ltm_matches = [{"id": 700, "content": "c", "metadata": None}]
        stats = await hypothesis.auto_ground_hypotheses(
            pool, self._embedder(),
            vllm_backends=["http://b"], vllm_model="m",
        )
        # Embedding path counted the single match as confirming (below threshold).
        assert stats.accumulated_confirming == 1
        assert stats.confirmed == 0

    @pytest.mark.asyncio
    async def test_llm_branch_still_searches_refute_when(self, monkeypatch):
        """T059: on the LLM-judge branch the dedicated refute_when counterexample
        search must still run. The judge only ever sees candidates fetched by the
        watch_for embedding, so a refuting observation with a DIFFERENT embedding
        would never be searched if the judge branch returned early. Here the judge
        returns confirms only (no refutes); Tier 3 must independently contribute
        the refuting id."""
        monkeypatch.setattr(config.settings, "hypothesis_grounding_llm_enabled", True)

        async def judge(budget, *, hypothesis, watch_for, candidates):
            # The judge, seeing only watch_for-similar rows, confirms 700 and
            # calls the counterexample irrelevant — it never flags a refute.
            return [700], []
        monkeypatch.setattr(hypothesis, "_llm_judge_hypothesis_evidence", judge)

        async def fake_ltp(pool_arg, edge_ids, strength=None):
            pass
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        row = self._pred_row()
        row["test_predicate"]["refute_when"] = "metformin raised glucose"
        row["test_predicate"]["refute_query_hint"] = "metformin raised glucose"
        pool = FakePool()
        pool.pending_rows = [row]
        # 700 is the confirming row the judge sees; 999 is the counterexample the
        # judge did not flag — only the refute_when search surfaces it as refuting.
        pool.ltm_matches = [
            {"id": 700, "content": "glucose fell", "metadata": None},
            {"id": 999, "content": "glucose rose after metformin", "metadata": None},
        ]
        stats = await hypothesis.auto_ground_hypotheses(
            pool, self._embedder(),
            vllm_backends=["http://b"], vllm_model="m",
        )
        # Pre-fix (early return on the judge branch) this was 0; the refute_when
        # search never ran on the default LLM path.
        assert stats.accumulated_refuting == 1
        assert stats.accumulated_confirming == 1

    @pytest.mark.asyncio
    async def test_budget_caps_llm_calls_per_pass(self, monkeypatch):
        """#2: at most hypothesis_grounding_llm_max_per_cycle judge calls; the
        rest fall through to embedding-only."""
        monkeypatch.setattr(config.settings, "hypothesis_grounding_llm_enabled", True)
        monkeypatch.setattr(config.settings, "hypothesis_grounding_llm_max_per_cycle", 1)
        calls = 0
        async def judge(budget, *, hypothesis, watch_for, candidates):
            nonlocal calls
            calls += 1
            return [], []  # all irrelevant
        monkeypatch.setattr(hypothesis, "_llm_judge_hypothesis_evidence", judge)

        pool = FakePool()
        pool.pending_rows = [self._pred_row(1), self._pred_row(2), self._pred_row(3)]
        pool.ltm_matches = [{"id": 700, "content": "c", "metadata": None}]
        await hypothesis.auto_ground_hypotheses(
            pool, self._embedder(),
            vllm_backends=["http://b"], vllm_model="m",
        )
        assert calls == 1, "budget of 1 must cap judge calls at 1 for the pass"


class TestLLMJudgeParsing:
    """Direct tests of _llm_judge_hypothesis_evidence: response parsing,
    index→id mapping, and the metadata.supports=false hard override."""

    class _FakeResp:
        def __init__(self, content):
            self._content = content
        def raise_for_status(self):
            pass
        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    class _FakeClient:
        def __init__(self, content):
            self._content = content
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False
        async def post(self, *a, **k):
            return TestLLMJudgeParsing._FakeResp(self._content)

    def _patch_http(self, monkeypatch, content):
        monkeypatch.setattr(
            hypothesis.httpx, "AsyncClient",
            lambda *a, **k: TestLLMJudgeParsing._FakeClient(content),
        )

    @pytest.mark.asyncio
    async def test_partitions_by_verdict_and_maps_index_to_id(self, monkeypatch):
        content = json.dumps({"judgments": [
            {"index": 1, "verdict": "confirms"},
            {"index": 2, "verdict": "refutes"},
            {"index": 3, "verdict": "irrelevant"},
        ]})
        self._patch_http(monkeypatch, content)
        budget = hypothesis._LLMGroundingBudget(backends=["http://b"], model="m", remaining=5)
        candidates = [
            {"id": 700, "content": "a", "metadata": None},
            {"id": 701, "content": "b", "metadata": None},
            {"id": 702, "content": "c", "metadata": None},
        ]
        conf, refu = await hypothesis._llm_judge_hypothesis_evidence(
            budget, hypothesis="h", watch_for="w", candidates=candidates)
        assert conf == [700]
        assert refu == [701]  # 702 irrelevant → neither

    @pytest.mark.asyncio
    async def test_supports_false_tag_overrides_llm_confirms(self, monkeypatch):
        content = json.dumps({"judgments": [{"index": 1, "verdict": "confirms"}]})
        self._patch_http(monkeypatch, content)
        budget = hypothesis._LLMGroundingBudget(backends=["http://b"], model="m", remaining=5)
        candidates = [{"id": 700, "content": "a", "metadata": {"supports": False}}]
        conf, refu = await hypothesis._llm_judge_hypothesis_evidence(
            budget, hypothesis="h", watch_for="w", candidates=candidates)
        assert conf == []
        assert refu == [700], "explicit supports=false must beat the LLM verdict"


# ──────────────────────────────────────────────────────────────
# T061 — verdict grading is IDEMPOTENT: a repeated confirm/refute must not re-apply LTP/LTD
# ──────────────────────────────────────────────────────────────


class _NoChangePool(FakePool):
    """execute() reports 'UPDATE 0' for a hypothesis status write — i.e. the row was ALREADY at that
    verdict, so update_hypothesis_status's `status IS DISTINCT FROM $2` guard changed nothing."""
    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))
        if "UPDATE symbol_hypotheses" in sql:
            return "UPDATE 0"
        return None


class TestVerdictIdempotency:

    @pytest.mark.asyncio
    async def test_reconfirm_already_grounded_hypothesis_does_not_reapply_ltp(self, monkeypatch):
        pool = _NoChangePool()
        pool.path_edges_for[42] = [100, 101, 102]
        ltp_calls = []
        async def fake_ltp(pool_arg, edge_ids, strength=None):
            ltp_calls.append(list(edge_ids))
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        graph = _GraphSubset(pool)
        await graph.confirm_hypothesis(42, evidence=[7, 8])
        assert ltp_calls == []                 # no real transition → LTP NOT re-applied (idempotent)

    @pytest.mark.asyncio
    async def test_update_hypothesis_status_sql_has_distinct_guard(self):
        # The idempotency rests on the SQL only counting a REAL change.
        pool = FakePool()
        await hypothesis.update_hypothesis_status(pool, 42, "grounded")
        sql = next(c[0] for c in pool.execute_calls if "UPDATE symbol_hypotheses" in c[0])
        assert "status IS DISTINCT FROM $2" in sql

    @pytest.mark.asyncio
    async def test_confirm_prediction_only_applies_ltp_on_real_transition(self, monkeypatch):
        # confirm_prediction gates LTP on the guarded UPDATE ... RETURNING yielding a row. A no-op
        # re-confirm (guard matches nothing → RETURNING None) must NOT re-strengthen the path.
        from nmem_sym.api import SymbolGraph

        class _G:
            def __init__(self, pool):
                self.pool = pool
            confirm_prediction = SymbolGraph.confirm_prediction

        class _Pool(FakePool):
            def __init__(self, returns_row):
                super().__init__()
                self._returns_row = returns_row
            async def fetchrow(self, sql, *args):
                self.fetchrow_calls.append((sql, args))
                if "UPDATE symbol_predictions" in sql:
                    assert "status IS DISTINCT FROM 'confirmed'" in sql   # the guard is wired
                    return {"causal_path_edges": [5, 6]} if self._returns_row else None
                return None

        ltp_calls = []
        async def fake_ltp(pool_arg, edge_ids, strength=None):
            ltp_calls.append(list(edge_ids))
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        await _G(_Pool(returns_row=True)).confirm_prediction(1)    # real transition
        await _G(_Pool(returns_row=False)).confirm_prediction(1)   # no-op re-confirm
        assert ltp_calls == [[5, 6]]           # applied ONCE — only on the real transition
