#!/usr/bin/env python3
"""Which intervention actually reduces the self-model's grip on hypotheses?

THE MEASUREMENT THIS FOLLOWS
----------------------------
On a restored copy of a reference agent's graph (745 nodes, 19 Sep) the chain is:

    nodes in graph        5.4% self
    ANN candidate pool    4.5% self   (no advantage)
    seed slots            6.9% self   (1.5x — the groundedness weighting)
    edge endpoints       17.7% self   (3.8x — avg degree 20.1 vs 5.3)
    HYPOTHESIS ENDPOINTS 53.1% self   (~7.7x overall)

So seeding is a minor term and CONNECTIVITY is the dominant amplifier: activation
spreads along edges, and degree compounds across hops. `find_novel_paths` already
rejects paths routed THROUGH hubs as intermediates — the comment cites one
`experiment` node holding 29% of edges — but deliberately allows hub ENDPOINTS,
which is precisely where self nodes appear.

WHAT THIS MEASURES
------------------
Candidate composition out of `find_novel_paths`, under interventions, plus the
CANDIDATE VOLUME each one costs. Volume matters as much as share: introspection is
a capability, not contamination — 31.7% of her hypotheses are
introspective-mechanistic and that channel produced the most valuable insight in
this work. An intervention that halves the self share by halving all hypothesis
generation is not a win, and an intervention that drives self endpoints to zero is
the option that was explicitly rejected.

The target is PROPORTIONATE representation, not elimination.

Read-only: activation runs with skip_plasticity=True and nothing here writes.

    python scripts/experiment_self_endpoint_share.py --dsn "$COPY_DSN"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys

SELF_PREFIX = 'self_'


async def _world_queries(conn, n: int):
    rows = await conn.fetch(
        """
        WITH world AS (
            SELECT label, embedding, id,
                   ntile($1) OVER (ORDER BY groundedness DESC, id) AS bucket
            FROM symbol_nodes
            WHERE NOT archived AND embedding IS NOT NULL
              AND node_type NOT LIKE 'self\\_%'
        ), ranked AS (
            SELECT label, embedding, bucket,
                   row_number() OVER (PARTITION BY bucket ORDER BY id) AS rn
            FROM world
        )
        SELECT label, embedding FROM ranked WHERE rn = 1 ORDER BY bucket
        """, n)
    return [(r['label'], json.loads(r['embedding'])) for r in rows]


async def _exploration_targets(conn, n: int, mode: str):
    """Targets the way dreamstate actually picks them — and two alternatives.

    THIS is the dominant lever, and the first version of this experiment missed it
    by querying from world content: that gave a 13.3% baseline against the 53.1%
    actually present in her stored hypotheses. The gap is upstream.

    `select_exploration_targets` scores `groundedness / (1 + activation_count)`
    behind a `groundedness >= 2` gate, with NO node-type filter. On her graph self
    nodes have median groundedness 4 because they are re-observed every cycle by
    design, while world content sits at median 1 — a fact mentioned once stays at
    1. So the gate admits 52.4% self despite self being 5.8% of the graph, and
    dreamstate begins half its explorations standing on a self node, which makes a
    self node the path's endpoint.

    modes:
      shipped   — as `select_exploration_targets` does it
      world     — world content only (what my first run measured)
      quota     — shipped scoring, but self targets capped at their share of the
                  graph. A QUOTA, not exclusion: introspection is a capability and
                  driving it to zero is the option the owner ruled out.
    """
    rows = await conn.fetch(
        """
        SELECT id, label, node_type, embedding,
               groundedness::float / (1.0 + activation_count) AS score
        FROM symbol_nodes
        WHERE NOT archived AND groundedness >= 2 AND embedding IS NOT NULL
        ORDER BY score DESC, last_activated ASC NULLS FIRST
        """)
    is_self = lambda r: r['node_type'].startswith(SELF_PREFIX)
    if mode == 'world':
        rows = [r for r in rows if not is_self(r)]
    elif mode == 'quota':
        total = await conn.fetchval(
            "SELECT count(*) FROM symbol_nodes WHERE NOT archived")
        self_total = await conn.fetchval(
            "SELECT count(*) FROM symbol_nodes WHERE NOT archived "
            "AND node_type LIKE 'self\\_%'")
        cap = max(1, round(n * self_total / total))     # proportionate, not zero
        kept, used = [], 0
        for r in rows:
            if is_self(r):
                if used >= cap:
                    continue
                used += 1
            kept.append(r)
        rows = kept
    return [(r['label'], json.loads(r['embedding'])) for r in rows[:n]]


async def _node_types(conn) -> dict[int, str]:
    return {r['id']: r['node_type'] for r in await conn.fetch(
        "SELECT id, node_type FROM symbol_nodes WHERE NOT archived")}


async def _hub_ids(conn, percentile: int) -> set[int]:
    """Degree-percentile hubs, computed the same way the shipped filter does."""
    rows = await conn.fetch(
        """
        WITH deg AS (
            SELECT n.id,
                   (SELECT count(*) FROM symbol_edges e
                     WHERE e.source_id = n.id OR e.target_id = n.id) AS d
            FROM symbol_nodes n WHERE NOT n.archived
        )
        SELECT id FROM deg
        WHERE d >= (SELECT percentile_disc($1::float / 100)
                      WITHIN GROUP (ORDER BY d) FROM deg)
        """, percentile)
    return {r['id'] for r in rows}


async def _candidates(pool, emb: str, label: str):
    """EXPLORATION_PARAMS, because that is what actually generates hypotheses.

    A first run used the default QUERY_PARAMS and produced 2 candidates across 12
    queries — far too few to conclude anything. `find_novel_paths` needs paths of
    at least `hypothesis_min_hops` (3), and the conservative query profile rarely
    reaches hop 3. Dreamstate, which generated her 482 hypotheses, uses the
    exploration profile (dreamstate.py:849).
    """
    from nmem_sym import activation, hypothesis
    res = await activation.spread_activation(
        pool, emb, label, params=activation.EXPLORATION_PARAMS,
        skip_plasticity=True)
    return await hypothesis.find_novel_paths(pool, res.activated_nodes)


def _classify(cands, types: dict[int, str]) -> dict:
    total = len(cands)
    self_ep = 0
    self_any = 0
    for c in cands:
        ids = c.path_node_ids
        ends = (ids[0], ids[-1])
        if any(types.get(i, '').startswith(SELF_PREFIX) for i in ends):
            self_ep += 1
        if any(types.get(i, '').startswith(SELF_PREFIX) for i in ids):
            self_any += 1
    return {
        'candidates': total,
        'self_endpoint': self_ep,
        'self_endpoint_pct': round(100.0 * self_ep / total, 1) if total else None,
        'self_anywhere_pct': round(100.0 * self_any / total, 1) if total else None,
    }


async def _run(pool, conn, queries, types, *, drop_hub_endpoints: set[int] | None,
               drop_self_endpoints: bool) -> dict:
    agg = []
    for label, emb in queries:
        cands = await _candidates(pool, emb, label)
        if drop_hub_endpoints is not None:
            cands = [c for c in cands
                     if c.path_node_ids[0] not in drop_hub_endpoints
                     and c.path_node_ids[-1] not in drop_hub_endpoints]
        if drop_self_endpoints:
            cands = [c for c in cands
                     if not types.get(c.path_node_ids[0], '').startswith(SELF_PREFIX)
                     and not types.get(c.path_node_ids[-1], '').startswith(SELF_PREFIX)]
        agg.append(_classify(cands, types))
    tot = sum(a['candidates'] for a in agg)
    sep = sum(a['self_endpoint'] for a in agg)
    return {
        'candidates': tot,
        'self_endpoint_pct': round(100.0 * sep / tot, 1) if tot else None,
        'median_per_query': statistics.median(
            [a['candidates'] for a in agg]) if agg else 0,
    }


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dsn', required=True)
    ap.add_argument('--queries', type=int, default=15)
    args = ap.parse_args()

    import logging
    logging.disable(logging.INFO)          # activation logs every hop

    import asyncpg
    from nmem_sym import activation, config

    conn = await asyncpg.connect(args.dsn)

    class _P:
        async def fetch(self, q, *a): return await conn.fetch(q, *a)
        async def fetchval(self, q, *a): return await conn.fetchval(q, *a)
        async def fetchrow(self, q, *a): return await conn.fetchrow(q, *a)
        async def execute(self, q, *a): return await conn.execute(q, *a)

    pool = _P()
    try:
        types = await _node_types(conn)
        queries = await _world_queries(conn, args.queries)
        if not queries:
            print("no world nodes to query with", file=sys.stderr)
            return 1

        self_n = sum(1 for t in types.values() if t.startswith(SELF_PREFIX))
        baseline_share = round(100.0 * self_n / len(types), 1)
        print(f"graph: {len(types)} nodes, {self_n} self ({baseline_share}%), "
              f"{len(queries)} queries\n", file=sys.stderr)

        results: dict[str, dict] = {}

        # The upstream arm: target selection, which is where the real skew is.
        for mode in ('shipped', 'world', 'quota'):
            tq = await _exploration_targets(conn, args.queries, mode)
            self_t = sum(1 for lbl, _ in tq
                         if any(types.get(i) and types[i].startswith(SELF_PREFIX)
                                for i in []) ) if False else None
            r = await _run(pool, conn, tq, types,
                           drop_hub_endpoints=None, drop_self_endpoints=False)
            r['targets'] = len(tq)
            results[f'T_targets_{mode}'] = r

        results['A_baseline'] = await _run(
            pool, conn, queries, types,
            drop_hub_endpoints=None, drop_self_endpoints=False)

        # B — extend the EXISTING hub rule to endpoints. The filter already
        # rejects hubs as intermediates; this is the same idea applied to the
        # position self nodes actually occupy. Content-agnostic: it does not know
        # what a self node is, only what a hub is.
        for pct in (99, 95, 90):
            hubs = await _hub_ids(conn, pct)
            hub_self = sum(1 for i in hubs if types.get(i, '').startswith(SELF_PREFIX))
            results[f'B_hub_endpoints_p{pct}'] = await _run(
                pool, conn, queries, types,
                drop_hub_endpoints=hubs, drop_self_endpoints=False)
            results[f'B_hub_endpoints_p{pct}']['hubs'] = len(hubs)
            results[f'B_hub_endpoints_p{pct}']['hubs_that_are_self'] = hub_self

        # C — remove the seeding advantage only (the 1.5x term), leaving
        # connectivity untouched. Isolates how much of the outcome seeding owns.
        original = activation.find_seed_nodes

        async def _unweighted_seeds(p, query_embedding, top_k=None):
            top_k = top_k or config.SEED_TOP_K
            pool_size = max(top_k * config.settings.seed_candidate_mult, top_k)
            rows = await p.fetch(
                """
                SELECT n.id, n.label, n.node_type, n.firing_threshold, n.salience,
                       n.groundedness, 1 - (n.embedding <=> $1::vector) AS similarity
                FROM symbol_nodes n
                WHERE NOT n.archived AND n.embedding IS NOT NULL
                ORDER BY n.embedding <=> $1::vector
                LIMIT $2
                """, json.dumps(query_embedding), pool_size)
            return [dict(r) for r in rows[:top_k]]

        activation.find_seed_nodes = _unweighted_seeds
        try:
            results['C_no_seed_weighting'] = await _run(
                pool, conn, queries, types,
                drop_hub_endpoints=None, drop_self_endpoints=False)
        finally:
            activation.find_seed_nodes = original

        # D — the REJECTED option, measured only as an upper bound. Excluding self
        # endpoints outright deletes the introspective channel, which the owner
        # explicitly ruled out. Included so the others can be judged against what
        # total suppression would buy.
        results['D_exclude_self_endpoints_REJECTED'] = await _run(
            pool, conn, queries, types,
            drop_hub_endpoints=None, drop_self_endpoints=True)

        base = results['A_baseline']
        print(f"{'intervention':38s} {'cands':>7s} {'self_ep%':>9s} "
              f"{'vs base':>9s} {'vol kept':>9s}", file=sys.stderr)
        for k, v in results.items():
            d = (round(v['self_endpoint_pct'] - base['self_endpoint_pct'], 1)
                 if v['self_endpoint_pct'] is not None
                 and base['self_endpoint_pct'] is not None else None)
            vol = (round(100.0 * v['candidates'] / base['candidates'], 1)
                   if base['candidates'] else None)
            print(f"{k:38s} {v['candidates']:>7d} "
                  f"{str(v['self_endpoint_pct']):>9s} {str(d):>9s} "
                  f"{str(vol) + '%':>9s}", file=sys.stderr)

        print(json.dumps({'graph_self_pct': baseline_share,
                          'results': results}, indent=2, default=str))
        return 0
    finally:
        await conn.close()


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
