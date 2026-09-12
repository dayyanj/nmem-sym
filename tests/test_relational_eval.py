"""Novelty-budget eval (design §14.4) — the falsifiable gate for `active`.

Pure-core tests: given a turn's node saliences + novelty flags + the situated boost,
does the eval correctly measure novel-node displacement and attention concentration,
and does the verdict gate a reinforcing boost? No DB.
"""
import pytest

from nmem_sym.relational_eval import (
    NodeSample, TurnNovelty, aggregate_novelty, turn_novelty, verdict,
)


def _n(nid, sal, novel=False):
    return NodeSample(node_id=nid, salience=sal, novel=novel)


def test_topk_no_boost_is_identity():
    # No boosts → boosted top-K == baseline top-K → zero displacement, zero share delta.
    nodes = [_n(1, 0.9), _n(2, 0.5, novel=True), _n(3, 0.2, novel=True)]
    t = turn_novelty(nodes, {}, top_k=2)
    assert t.displaced_novel == 0
    assert t.base_boosted_share == 0.0 and t.boost_boosted_share == 0.0
    assert t.base_novel_in_topk == t.boost_novel_in_topk == 1     # node 2 in top-2


def test_boost_displaces_a_novel_node():
    # Baseline top-2 = {1(0.9), 2(0.5 novel)}. Boosting node 3 (relationship) by +0.4 →
    # 3 scores 0.6, knocks the novel node 2 out of top-2.
    nodes = [_n(1, 0.9), _n(2, 0.5, novel=True), _n(3, 0.2)]
    t = turn_novelty(nodes, {3: 0.4}, top_k=2)
    assert t.base_novel_in_topk == 1 and t.boost_novel_in_topk == 0
    assert t.displaced_novel == 1                                 # the novelty-erosion signal
    assert t.boost_boosted_share > t.base_boosted_share          # concentration rose


def test_boost_that_changes_nothing_has_no_displacement():
    # Boosting an already-top node doesn't evict anyone.
    nodes = [_n(1, 0.9), _n(2, 0.8), _n(3, 0.1, novel=True)]
    t = turn_novelty(nodes, {1: 0.5}, top_k=2)
    assert t.displaced_novel == 0


def test_quota_actuator_prevents_the_displacement_the_ablation_causes():
    # Same turn as test_boost_displaces_a_novel_node: ablation (quota=0) evicts the novel
    # node; the quota actuator (quota>=1) protects it → zero displacement.
    nodes = [_n(1, 0.9), _n(2, 0.5, novel=True), _n(3, 0.2)]
    ablation = turn_novelty(nodes, {3: 0.4}, top_k=2, novelty_quota=0)
    actuator = turn_novelty(nodes, {3: 0.4}, top_k=2, novelty_quota=1)
    assert ablation.displaced_novel == 1        # unsafe
    assert actuator.displaced_novel == 0        # novelty budget preserved by construction


def test_turn_novelty_degenerate_returns_none():
    assert turn_novelty([], {5: 0.3}, top_k=4) is None
    assert turn_novelty([_n(1, 0.5)], {}, top_k=0) is None


def test_aggregate_and_pass_verdict():
    # Two calm turns (no displacement) → PASS.
    turns = [
        TurnNovelty(k=4, base_novel_in_topk=2, boost_novel_in_topk=2, displaced_novel=0,
                    base_boosted_share=0.25, boost_boosted_share=0.25),
        TurnNovelty(k=4, base_novel_in_topk=1, boost_novel_in_topk=1, displaced_novel=0,
                    base_boosted_share=0.0, boost_boosted_share=0.25),
    ]
    agg = aggregate_novelty(turns)
    assert agg["turns"] == 2 and agg["mean_displaced_novel"] == 0.0
    assert agg["mean_boosted_share_delta"] == pytest.approx(0.125)
    ok, why = verdict(agg)
    assert ok and "novelty preserved" in why


def test_verdict_fails_on_displacement():
    turns = [TurnNovelty(k=4, base_novel_in_topk=2, boost_novel_in_topk=0,
                         displaced_novel=2, base_boosted_share=0.0, boost_boosted_share=0.5)]
    ok, why = verdict(aggregate_novelty(turns))
    assert not ok and "displacement" in why


def test_verdict_fails_on_concentration():
    # Low displacement but a big concentration jump → still fails (over-concentration).
    turns = [TurnNovelty(k=4, base_novel_in_topk=1, boost_novel_in_topk=1, displaced_novel=0,
                         base_boosted_share=0.0, boost_boosted_share=0.75)]
    ok, why = verdict(aggregate_novelty(turns))
    assert not ok and "concentration" in why


def test_verdict_fails_on_no_data():
    ok, why = verdict(aggregate_novelty([]))
    assert not ok and "no turns" in why


# ── gatherer: a failed stance read must NOT count as a passing turn (codex) ────

class _EvalPool:
    def __init__(self, node_ids): self._node_ids = node_ids
    async def fetch(self, sql, *a):
        if "FROM symbol_surfacing_ledger" in sql:
            return [{"node_ids": self._node_ids}]
        if "FROM symbol_nodes" in sql:
            return [{"id": i, "salience": 0.5, "activation_count": i} for i in self._node_ids]
        raise AssertionError(sql[:50])


@pytest.mark.asyncio
async def test_gather_skips_failed_stance_reads(monkeypatch):
    from nmem_sym import config as cfg
    from nmem_sym import relational_eval as rev
    from nmem_sym import relational_surface as rs
    from nmem_sym.relational_surface import RelationalDirective
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", True)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "canary")

    async def _boom(*a, **k):
        return RelationalDirective(input_state="error")     # every stance read fails
    monkeypatch.setattr(rs, "situated_directive_for", _boom)

    turns = await rev.gather_turn_samples(_EvalPool([1, 2, 3, 4]), owner_agent="m", window_turns=5)
    assert turns == []                                       # failed reads excluded, not scored
    rep = await rev.novelty_budget_report(_EvalPool([1, 2, 3, 4]), owner_agent="m", window_turns=5)
    assert rep["passed"] is False and "no turns" in rep["reason"]   # fails closed


@pytest.mark.asyncio
async def test_gather_scores_ok_stance_reads(monkeypatch):
    from nmem_sym import config as cfg
    from nmem_sym import relational_eval as rev
    from nmem_sym import relational_surface as rs
    from nmem_sym.relational_surface import RelationalDirective
    monkeypatch.setattr(cfg.settings, "relational_surfacing_enabled", True)
    monkeypatch.setattr(cfg.settings, "relational_surfacing_mode", "canary")

    async def _ok(*a, **k):
        return RelationalDirective(input_state="ok", attention_boost={1: 0.4})
    monkeypatch.setattr(rs, "situated_directive_for", _ok)

    turns = await rev.gather_turn_samples(_EvalPool([1, 2, 3, 4]), owner_agent="m", window_turns=5)
    assert len(turns) == 1                                   # the one turn scored
