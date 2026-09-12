"""Novelty-budget eval for the relational surface (design §14.4, §14.8).

Before the situated attention boost may go ``active``, we must show it does NOT erode
the novelty budget — it must not systematically displace novel / under-explored nodes
from the attended set in favour of the (already-strong) grounded-relationship nodes it
boosts. Engagement→attention is self-reinforcing; this is the falsifiable gate the
design requires before promotion.

**Method — counterfactual, offline, runs while still in canary (changes nothing).**
Replay recent turns' activated node sets; rank each by node salience *with* and
*without* the situated boost; measure (a) how many NOVEL nodes the boost pushes out of
the top-K attended set (displacement — the primary novelty-erosion signal), and (b) how
much attention mass concentrates on the boosted nodes (share delta). The boost model is
the leading actuator's: ``priority = salience + boost`` (recall-ranking, §14.7 Q1); if a
different actuator ships, only ``_boosted_score`` changes.

A node is NOVEL for a turn if its lifetime ``activation_count`` sits at/below a low
quantile of that turn's activated set — the rarely-visited nodes are where exploration
lives, and they are exactly what a reinforcing boost would crowd out.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class NodeSample:
    node_id: int
    salience: float
    novel: bool


@dataclass(frozen=True)
class TurnNovelty:
    k: int
    base_novel_in_topk: int      # novel nodes attended (top-K) WITHOUT the boost
    boost_novel_in_topk: int     # …WITH the boost
    displaced_novel: int         # novel nodes in the baseline top-K that the boost removed
    base_boosted_share: float    # fraction of top-K that are boosted (relationship) nodes, baseline
    boost_boosted_share: float   # …with the boost applied


def _top_k_ids(scored: dict, k: int) -> set:
    """Ids of the k highest scores. Deterministic tie-break on id (desc score, asc id)."""
    if k <= 0 or not scored:
        return set()
    ordered = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
    return {nid for nid, _ in ordered[:k]}


def turn_novelty(nodes: list[NodeSample], boosts: dict, *, top_k: int,
                 novelty_quota: int = 0) -> TurnNovelty | None:
    """Counterfactual novelty for ONE turn. ``boosts`` maps node_id → additive boost
    (only the situated relationship nodes appear). ``novelty_quota`` selects the ACTUATOR:
    0 = plain boost re-rank (the unsafe ablation); >0 = the novelty-quota actuator
    (``relational_surface.select_attended``) that reserves slots for competitive novel
    nodes — the eval then measures the REAL active behaviour. Returns None for an
    empty/degenerate turn so it doesn't skew the aggregate."""
    if top_k <= 0 or not nodes:
        return None
    k = min(top_k, len(nodes))
    base = {n.node_id: n.salience for n in nodes}
    novel_ids = {n.node_id for n in nodes if n.novel}
    boosted_ids = {nid for nid, b in boosts.items() if b > 0.0}

    base_top = _top_k_ids(base, k)
    if novelty_quota > 0:
        from nmem_sym.relational_surface import AttendCandidate, select_attended
        cands = [AttendCandidate(node_id=n.node_id, base=n.salience, novel=n.novel) for n in nodes]
        boost_top = select_attended(cands, boosts, k=k, novelty_quota=novelty_quota)
    else:
        boosted = {n.node_id: n.salience + float(boosts.get(n.node_id, 0.0)) for n in nodes}
        boost_top = _top_k_ids(boosted, k)

    base_novel = base_top & novel_ids
    displaced = base_novel - boost_top          # novel, was attended, boost knocked it out
    return TurnNovelty(
        k=k,
        base_novel_in_topk=len(base_novel),
        boost_novel_in_topk=len(boost_top & novel_ids),
        displaced_novel=len(displaced),
        base_boosted_share=len(base_top & boosted_ids) / k,
        boost_boosted_share=len(boost_top & boosted_ids) / k,
    )


def aggregate_novelty(turns: list[TurnNovelty]) -> dict:
    """Aggregate per-turn novelty into the eval summary. ``turns`` excludes Nones."""
    n = len(turns)
    if n == 0:
        return {"turns": 0, "turns_with_boost": 0, "mean_displaced_novel": 0.0,
                "mean_base_novel_in_topk": 0.0, "mean_boost_novel_in_topk": 0.0,
                "mean_boosted_share_delta": 0.0}
    with_boost = [t for t in turns if t.boost_boosted_share > 0.0 or t.base_boosted_share > 0.0]
    return {
        "turns": n,
        "turns_with_boost": len(with_boost),
        "mean_displaced_novel": sum(t.displaced_novel for t in turns) / n,
        "mean_base_novel_in_topk": sum(t.base_novel_in_topk for t in turns) / n,
        "mean_boost_novel_in_topk": sum(t.boost_novel_in_topk for t in turns) / n,
        "mean_boosted_share_delta":
            sum(t.boost_boosted_share - t.base_boosted_share for t in turns) / n,
    }


def verdict(agg: dict, *, max_mean_displacement: float = 0.25,
            max_share_delta: float = 0.20) -> tuple[bool, str]:
    """PASS iff the boost preserves the novelty budget: it displaces few novel nodes on
    average AND does not sharply concentrate attention on relationship nodes. Thresholds
    are deliberately strict — this gates a self-reinforcing loop. Returns (passed, why)."""
    if agg.get("turns", 0) == 0:
        return False, "no turns sampled — cannot assert novelty preservation"
    disp = agg["mean_displaced_novel"]
    dshare = agg["mean_boosted_share_delta"]
    if disp > max_mean_displacement:
        return False, (f"novel displacement {disp:.3f}/turn > {max_mean_displacement} "
                       "— boost crowds out under-explored nodes")
    if dshare > max_share_delta:
        return False, (f"attention concentration Δ {dshare:.3f} > {max_share_delta} "
                       "— boost over-concentrates on relationship nodes")
    return True, (f"novelty preserved: displacement {disp:.3f}/turn, "
                  f"concentration Δ {dshare:.3f} over {agg['turns']} turns")


# ── DB gatherer (offline; reads ledger + node novelty, computes the situated boost) ──

async def gather_turn_samples(
    pool, *, owner_agent: str, window_turns: int = 300,
    novelty_quantile: float = 0.25, top_k: int = 12, novelty_quota: int = 0,
) -> list[TurnNovelty]:
    """Replay the most recent ``window_turns`` activation-ledger turns for ``owner`` into
    per-turn novelty results. Each turn: resolve the activated nodes' salience +
    lifetime activation_count, mark the bottom-``novelty_quantile`` by activation_count
    as novel, compute the situated relational boost over that node set, and score it.
    Best-effort → [] on any read error (eval never perturbs the agent)."""
    from nmem_sym import relational_surface as rs
    import json
    if rs.mode() == "off":
        return []
    try:
        rows = await pool.fetch(
            """
            SELECT node_ids FROM symbol_surfacing_ledger
            WHERE agent_id = $1 AND surface_kind = 'activation' AND node_ids <> '[]'::jsonb
            ORDER BY surfaced_at DESC NULLS LAST
            LIMIT $2
            """,
            owner_agent, int(window_turns),
        )
    except Exception:  # noqa: BLE001
        log.warning("gather_turn_samples: ledger read failed", exc_info=True)
        return []

    out: list[TurnNovelty] = []
    for r in rows:
        v = r["node_ids"]
        try:
            ids = [int(x) for x in (json.loads(v) if isinstance(v, str) else (v or []))]
        except (TypeError, ValueError):
            ids = []
        ids = sorted(set(ids))
        if len(ids) < 2:
            continue
        try:
            nrows = await pool.fetch(
                "SELECT id, salience, activation_count FROM symbol_nodes WHERE id = ANY($1::bigint[])",
                ids)
        except Exception:  # noqa: BLE001
            log.warning("gather_turn_samples: node resolve failed", exc_info=True)
            return out
        if not nrows:
            continue
        counts = sorted(int(n["activation_count"] or 0) for n in nrows)
        # bottom-quantile activation_count = novel/under-explored for THIS turn
        idx = max(0, min(len(counts) - 1, int(len(counts) * novelty_quantile)))
        novelty_cut = counts[idx]
        nodes = [
            NodeSample(node_id=int(n["id"]), salience=float(n["salience"] or 0.0),
                       novel=int(n["activation_count"] or 0) <= novelty_cut)
            for n in nrows
        ]
        # The situated boost this turn would produce (grounded relationships present now).
        directive = await rs.situated_directive_for(
            pool, owner_agent=owner_agent, active_node_ids=[n.node_id for n in nodes])
        # A FAILED stance read (input_state='error') yields an empty boost that would
        # score as a passing, no-displacement turn — so a systematic read failure could
        # falsely approve the promotion gate. Drop such turns; if ALL fail, the aggregate
        # sees 0 turns and the verdict fails closed (codex).
        if directive.input_state == "error":
            continue
        tn = turn_novelty(nodes, directive.attention_boost or {}, top_k=top_k,
                          novelty_quota=novelty_quota)
        if tn is not None:
            out.append(tn)
    return out


async def novelty_budget_report(
    pool, *, owner_agent: str, window_turns: int = 300,
    top_k: int | None = None, novelty_quota: int | None = None,
) -> dict:
    """End-to-end: gather → aggregate → verdict. ``top_k``/``novelty_quota`` default to
    the live actuator config (``relational_surface.attend_params``), so a bare call
    evaluates exactly what `active` would do. Pass ``novelty_quota=0`` for the unsafe
    (no-quota) ablation. Safe to call in canary; mutates nothing."""
    from nmem_sym.relational_surface import attend_params
    k_cfg, quota_cfg = attend_params()
    k = k_cfg if top_k is None else int(top_k)
    quota = quota_cfg if novelty_quota is None else int(novelty_quota)
    turns = await gather_turn_samples(pool, owner_agent=owner_agent,
                                      window_turns=window_turns, top_k=k, novelty_quota=quota)
    agg = aggregate_novelty(turns)
    passed, reason = verdict(agg)
    return {**agg, "top_k": k, "novelty_quota": quota, "passed": passed, "reason": reason}
