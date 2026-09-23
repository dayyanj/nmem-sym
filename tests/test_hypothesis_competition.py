"""Competition-machinery integrity — T012 / T013 / T014.

  T012 — a grounding pass processes a batch fetched once; when one row grounds
    and supersedes a competitor, a later iteration's stale snapshot of that
    competitor must NOT re-transition it. update_hypothesis_status is now atomic-
    guarded on status and returns whether the transition applied; the loop skips
    side-effects on a no-op.
  T013 — path hypotheses collect their edge sequence from ADJACENT path pairs
    only, not every incoming edge of a path node (an off-path convergence edge
    used to be credited to the path).
  T014 — a grounded hypothesis supersedes ONLY competitors judged mutually
    exclusive with it (LLM), conservatively superseding nothing without positive
    exclusivity evidence; the flag off restores supersede-all.

DB-free: FakePools capture SQL and return canned rows.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from nmem_sym import config, hypothesis
from nmem_sym.activation import ActivatedNode


# ── T012: atomic resurrection guard ───────────────────────────────────────────


class TagPool:
    """execute() returns a fixed command tag (asyncpg-style); records calls."""

    def __init__(self, tag="UPDATE 1"):
        self.tag = tag
        self.execute_calls: list[tuple[str, tuple]] = []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))
        return self.tag

    async def fetch(self, sql, *args):
        return []

    async def fetchrow(self, sql, *args):
        return None


class TestT012Guard:

    @pytest.mark.asyncio
    async def test_noop_returns_false_and_skips_ledger(self, monkeypatch):
        verdicts = []
        async def fake_record(pool, hid, status):
            verdicts.append((hid, status))
        monkeypatch.setattr(hypothesis, "record_verdict", fake_record)
        pool = TagPool(tag="UPDATE 0")  # guard rejected the row
        ok = await hypothesis.update_hypothesis_status(
            pool, 42, "grounded", require_status=("speculative",))
        assert ok is False
        assert verdicts == [], "no ledger write when the guarded UPDATE is a no-op"

    @pytest.mark.asyncio
    async def test_success_returns_true_and_ledgers(self, monkeypatch):
        verdicts = []
        async def fake_record(pool, hid, status):
            verdicts.append((hid, status))
        monkeypatch.setattr(hypothesis, "record_verdict", fake_record)
        pool = TagPool(tag="UPDATE 1")
        ok = await hypothesis.update_hypothesis_status(
            pool, 42, "grounded", require_status=("speculative",))
        assert ok is True
        assert verdicts == [(42, "grounded")]

    @pytest.mark.asyncio
    async def test_guard_sql_and_args(self):
        pool = TagPool()
        await hypothesis.update_hypothesis_status(
            pool, 42, "grounded", require_status=("speculative",))
        sql, args = pool.execute_calls[0]
        assert "status = ANY($5)" in sql
        assert args[4] == ["speculative"]

    @pytest.mark.asyncio
    async def test_no_require_status_passes_null(self):
        pool = TagPool()
        await hypothesis.update_hypothesis_status(pool, 42, "archived")
        assert pool.execute_calls[0][1][4] is None

    @pytest.mark.asyncio
    async def test_none_tag_treated_as_applied(self, monkeypatch):
        """A fake/legacy pool returning None from execute → applied (backward-
        compatible; the existing grounding tests rely on this)."""
        async def fake_record(pool, hid, status):
            pass
        monkeypatch.setattr(hypothesis, "record_verdict", fake_record)
        class NonePool(TagPool):
            async def execute(self, sql, *args):
                self.execute_calls.append((sql, args))
                return None
        ok = await hypothesis.update_hypothesis_status(
            NonePool(), 42, "grounded", require_status=("speculative",))
        assert ok is True


class GuardRejectGroundingPool:
    """Grounding pool where the status transition UPDATE is rejected by the
    guard (returns 'UPDATE 0'), simulating a row an earlier iteration superseded."""

    def __init__(self, pending, ltm):
        self.pending = pending
        self.ltm = ltm
        self.execute_calls: list[tuple[str, tuple]] = []

    async def fetch(self, sql, *args):
        if "FROM symbol_hypotheses" in sql and "status = 'speculative'" in sql:
            return self.pending
        if "FROM nmem_long_term_memory" in sql:
            return self.ltm
        return []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))
        if "SET status = $2" in sql:
            return "UPDATE 0"   # guard rejects the stale transition
        return "UPDATE 1"

    async def fetchrow(self, sql, *args):
        return None


class TestT012LoopSkipsSideEffects:

    @pytest.mark.asyncio
    async def test_guard_noop_skips_supersede_and_ltp(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        # a row that reaches the confirm threshold via the fuzzy path (3 matches)
        pending = [{
            "id": 42, "description": "claim", "path_edges": [100],
            "path_nodes": [50, 51], "created_at": "2026-06-01",
            "test_predicate": None, "evidence_confirming": 0,
            "evidence_refuting": 0, "hypothesis_type": "path_bridge",
        }]
        ltm = [{"id": 700, "metadata": None}, {"id": 701, "metadata": None},
               {"id": 702, "metadata": None}]
        pool = GuardRejectGroundingPool(pending, ltm)

        superseded_calls = []
        async def spy_supersede(pool_arg, hid, **kw):
            superseded_calls.append(hid)
            return 0
        monkeypatch.setattr(hypothesis, "supersede_competitors", spy_supersede)
        ltp_calls = []
        async def fake_ltp(pool_arg, edge_ids, strength=None):
            ltp_calls.append(list(edge_ids))
        import nmem_sym.plasticity as plasticity
        monkeypatch.setattr(plasticity, "apply_ltp", fake_ltp)

        embedder = MagicMock()
        embedder.embed = MagicMock(return_value=[0.1] * 384)
        stats = await hypothesis.auto_ground_hypotheses(pool, embedder)
        # The guard rejected the transition → NO grounding side-effects.
        assert stats.confirmed == 0
        assert stats.superseded == 0
        assert superseded_calls == [], "must not supersede from a stale, guarded-out ground"
        assert ltp_calls == [], "must not LTP when the transition didn't apply"


# ── T013: adjacent-pair edge collection ───────────────────────────────────────


class GraphPool:
    async def fetch(self, sql, *args):
        return []

    async def fetchval(self, sql, *args):
        return None

    async def fetchrow(self, sql, *args):
        return None


def _anode(nid, hop, path, edges_in):
    return ActivatedNode(id=nid, label=f"n{nid}", node_type="concept",
                         activation=1.0, hop=hop, path=path, edges_in=edges_in)


class TestT013PathEdges:

    @pytest.mark.asyncio
    async def test_offpath_convergence_edge_excluded(self):
        """Path 1->2->3->4. Node 3 ALSO receives an off-path edge (99) from node
        99. The hypothesis's edge sequence must be the adjacent-pair edges
        [11,12,13] only — never the converging off-path edge 99."""
        a = _anode(1, 0, [1], [])
        b = _anode(2, 1, [1, 2],
                   [{"edge_id": 11, "source_id": 1, "edge_type": "causes", "weight": 1.0}])
        c = _anode(3, 2, [1, 2, 3], [
            {"edge_id": 12, "source_id": 2, "edge_type": "causes", "weight": 1.0},
            {"edge_id": 99, "source_id": 99, "edge_type": "related_to", "weight": 1.0},
        ])
        d = _anode(4, 3, [1, 2, 3, 4],
                   [{"edge_id": 13, "source_id": 3, "edge_type": "causes", "weight": 1.0}])
        cands = await hypothesis.find_novel_paths(GraphPool(), [a, b, c, d])
        assert len(cands) == 1
        cand = cands[0]
        assert cand.path_node_ids == [1, 2, 3, 4]
        assert set(cand.path_edge_ids) == {11, 12, 13}
        assert 99 not in cand.path_edge_ids, "off-path convergence edge must not be credited"


# ── T014: exclusivity-gated supersession ──────────────────────────────────────


class SupersedePool:
    def __init__(self, winner, comp_rows, moved=None):
        self.winner = winner
        self.comp_rows = comp_rows
        self.moved = moved if moved is not None else []
        self.fetch_calls: list[tuple[str, tuple]] = []

    async def fetchrow(self, sql, *args):
        if "SELECT description, competes_with" in sql:
            return self.winner
        return None

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        if "SELECT id, description" in sql and "status = 'speculative'" in sql:
            return self.comp_rows
        if "UPDATE symbol_hypotheses" in sql and "superseded" in sql:
            return self.moved
        return []

    async def execute(self, sql, *args):
        return "UPDATE 1"


def _update_call(pool):
    return [c for c in pool.fetch_calls
            if "UPDATE symbol_hypotheses" in c[0] and "superseded" in c[0]]


class TestT014ExclusivitySupersession:

    def _winner(self):
        return {"description": "A increases B", "competes_with": json.dumps([10, 20])}

    def _comps(self):
        return [{"id": 10, "description": "A decreases B"},
                {"id": 20, "description": "A improves B's reliability"}]

    @pytest.mark.asyncio
    async def test_flag_off_supersedes_all(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_supersession_requires_exclusivity", False)
        monkeypatch.setattr(hypothesis, "record_verdicts_bulk",
                            lambda *a, **k: _noop())
        pool = SupersedePool(self._winner(), self._comps(), moved=[{"id": 10}, {"id": 20}])
        n = await hypothesis.supersede_competitors(pool, 1)
        assert n == 2
        upd = _update_call(pool)
        assert upd and sorted(upd[0][1][1]) == [10, 20], "flag off → supersede all"

    @pytest.mark.asyncio
    async def test_only_exclusive_superseded(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_supersession_requires_exclusivity", True)
        monkeypatch.setattr(config.settings, "vllm_backends", ["http://b"])
        monkeypatch.setattr(config.settings, "vllm_model", "m")
        monkeypatch.setattr(hypothesis, "record_verdicts_bulk",
                            lambda *a, **k: _noop())
        async def judge(backends, model, winner, competitors, *, budget=None):
            return {10}, True  # only the contradictory one is exclusive
        monkeypatch.setattr(hypothesis, "_llm_judge_exclusivity", judge)
        pool = SupersedePool(self._winner(), self._comps(), moved=[{"id": 10}])
        n = await hypothesis.supersede_competitors(
            pool, 1, vllm_backends=["http://b"], vllm_model="m")
        assert n == 1
        upd = _update_call(pool)
        assert upd and upd[0][1][1] == [10], "only the exclusive competitor superseded"

    @pytest.mark.asyncio
    async def test_no_llm_supersedes_nothing(self, monkeypatch):
        """Conservative fallback: requires-exclusivity on but no LLM backend →
        no positive exclusivity evidence → supersede nothing."""
        monkeypatch.setattr(
            config.settings, "hypothesis_supersession_requires_exclusivity", True)
        monkeypatch.setattr(config.settings, "vllm_backends", [])
        monkeypatch.setattr(config.settings, "vllm_model", "")
        pool = SupersedePool(self._winner(), self._comps())
        n = await hypothesis.supersede_competitors(pool, 1)
        assert n == 0
        assert _update_call(pool) == [], "no UPDATE when nothing is exclusive"

    @pytest.mark.asyncio
    async def test_all_compatible_supersedes_nothing(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_supersession_requires_exclusivity", True)
        async def judge(backends, model, winner, competitors, *, budget=None):
            return set(), True  # LLM judged all compatible
        monkeypatch.setattr(hypothesis, "_llm_judge_exclusivity", judge)
        pool = SupersedePool(self._winner(), self._comps())
        n = await hypothesis.supersede_competitors(
            pool, 1, vllm_backends=["http://b"], vllm_model="m")
        assert n == 0
        assert _update_call(pool) == []

    @pytest.mark.asyncio
    async def test_llm_error_supersedes_nothing(self, monkeypatch):
        monkeypatch.setattr(
            config.settings, "hypothesis_supersession_requires_exclusivity", True)
        async def judge(backends, model, winner, competitors, *, budget=None):
            return None, False  # LLM error
        monkeypatch.setattr(hypothesis, "_llm_judge_exclusivity", judge)
        pool = SupersedePool(self._winner(), self._comps())
        n = await hypothesis.supersede_competitors(
            pool, 1, vllm_backends=["http://b"], vllm_model="m")
        assert n == 0


async def _noop():
    return None


class TestNoEvidenceStillRenormalizes:
    """T015 (codex): a row with no new evidence must still renormalise, so an
    exclusivity judging (which also retries unjudged rows) runs each pass."""

    @pytest.mark.asyncio
    async def test_recompute_runs_once_per_pass_even_with_no_evidence(self, monkeypatch):
        """The batch recompute runs ONCE after the row loop regardless of whether
        any row had new evidence — so unjudged rows are retried and posteriors
        stay current without per-transition bookkeeping."""
        monkeypatch.setattr(config.settings, "hypothesis_posterior_enabled", True)
        monkeypatch.setattr(
            config.settings, "hypothesis_grounding_exclude_self_authored", False)
        calls = []
        async def spy_recompute(pool, **kw):
            calls.append(kw)
        monkeypatch.setattr(
            hypothesis, "recompute_exclusivity_posteriors", spy_recompute)

        pending = [{"id": 42, "description": "d", "path_edges": [100],
                    "path_nodes": [50], "created_at": "2026-06-01",
                    "test_predicate": None, "evidence_confirming": 0,
                    "evidence_refuting": 0, "hypothesis_type": "path_bridge"}]

        class _P:
            async def fetch(self, sql, *a):
                if "FROM symbol_hypotheses" in sql and "status = 'speculative'" in sql:
                    return pending
                return []                       # no LTM matches → no evidence
            async def execute(self, sql, *a):
                return "UPDATE 1"
            async def fetchrow(self, sql, *a):
                return None

        emb = MagicMock()
        emb.embed = MagicMock(return_value=[0.1] * 384)
        stats = await hypothesis.auto_ground_hypotheses(_P(), emb)
        assert stats.skipped_no_evidence == 1
        assert len(calls) == 1, "recompute runs exactly once per pass"


class TestExclusivityJudgeParsing:

    class _FakeResp:
        def __init__(self, content): self._content = content
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": self._content}}]}

    class _FakeClient:
        def __init__(self, content): self._content = content
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, *a, **k):
            return TestExclusivityJudgeParsing._FakeResp(self._content)

    @pytest.mark.asyncio
    async def test_partitions_exclusive_from_compatible(self, monkeypatch):
        content = json.dumps({"judgments": [
            {"index": 1, "relation": "exclusive"},
            {"index": 2, "relation": "compatible"},
        ]})
        monkeypatch.setattr(hypothesis.httpx, "AsyncClient",
                            lambda *a, **k: self._client(content))
        out, complete = await hypothesis._llm_judge_exclusivity(
            ["http://b"], "m", "A increases B",
            [{"id": 10, "description": "A decreases B"},
             {"id": 20, "description": "A improves B's reliability"}])
        assert out == {10} and complete is True

    @pytest.mark.asyncio
    async def test_empty_competitors_returns_empty(self):
        out, complete = await hypothesis._llm_judge_exclusivity(["http://b"], "m", "x", [])
        assert out == set() and complete is True

    @pytest.mark.asyncio
    async def test_no_backend_returns_none(self):
        out, complete = await hypothesis._llm_judge_exclusivity([], "m", "x",
                                                      [{"id": 1, "description": "y"}])
        assert out is None and complete is False

    def _client(self, content):
        return TestExclusivityJudgeParsing._FakeClient(content)


class TestExclusivityBudget:
    """Codex: the per-pass exclusivity-call budget bounds worst-case cost."""

    @pytest.mark.asyncio
    async def test_budget_caps_chunk_calls(self, monkeypatch):
        calls = []
        async def fake_call(backends, model, winner, chunk):
            calls.append(len(chunk))
            return set()
        monkeypatch.setattr(hypothesis, "_exclusivity_judge_call", fake_call)
        comps = [{"id": i, "description": f"d{i}"} for i in range(35)]  # 4 chunks
        budget = hypothesis._ExclusivityBudget(remaining=2)
        await hypothesis._llm_judge_exclusivity(
            ["http://b"], "m", "w", comps, budget=budget)
        assert len(calls) == 2, "only 2 chunks judged before the budget ran out"
        assert budget.remaining == 0

    @pytest.mark.asyncio
    async def test_exhausted_budget_returns_none(self, monkeypatch):
        async def fake_call(*a, **k):
            raise AssertionError("must not call with no budget")
        monkeypatch.setattr(hypothesis, "_exclusivity_judge_call", fake_call)
        budget = hypothesis._ExclusivityBudget(remaining=0)
        out, complete = await hypothesis._llm_judge_exclusivity(
            ["http://b"], "m", "w", [{"id": 1, "description": "d"}], budget=budget)
        assert out is None, "nothing judged → no positive exclusivity evidence"
        assert complete is False, "budget-skipped → incomplete, eligible for retry"

    @pytest.mark.asyncio
    async def test_partial_budget_is_incomplete_but_keeps_edges(self, monkeypatch):
        """Codex: some chunks judged, some budget-skipped → complete=False (so the
        caller leaves the row eligible for retry) yet the confirmed edges return."""
        async def fake_call(backends, model, winner, chunk):
            return {chunk[0]["id"]}
        monkeypatch.setattr(hypothesis, "_exclusivity_judge_call", fake_call)
        comps = [{"id": i, "description": "d"} for i in range(25)]  # 3 chunks
        budget = hypothesis._ExclusivityBudget(remaining=2)
        out, complete = await hypothesis._llm_judge_exclusivity(
            ["http://b"], "m", "w", comps, budget=budget)
        assert complete is False, "one chunk was budget-skipped"
        assert out is not None and out, "confirmed edges from the judged chunks kept"


class TestExclusivityOversizedClaims:
    """Codex: a claim too long to fit the judge input is conservatively not
    superseded — its full scope/conditions are never truncated away."""

    @pytest.mark.asyncio
    async def test_oversized_winner_supersedes_nothing(self):
        # Returns before any HTTP call, so no client mock is needed.
        out = await hypothesis._exclusivity_judge_call(
            ["http://b"], "m", "x" * (hypothesis._EXCL_MAX_DESC + 1),
            [{"id": 1, "description": "d"}])
        assert out == set()
