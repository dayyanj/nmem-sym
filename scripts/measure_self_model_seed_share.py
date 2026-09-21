#!/usr/bin/env python3
"""Measure how much of activation seeding the SELF-MODEL takes.

WHY THIS EXISTS
---------------
`find_seed_nodes` ranks candidates by

    similarity * (1 + ln(groundedness) / ln(max_groundedness))

with no node-type filter, and `max_groundedness` is taken across ALL live nodes.
The diagnosis measured self-model nodes at groundedness 90 against world content
at 2, so the weighting systematically favours the agent's telemetry about itself
over the domain content it is supposed to reason about. Those seeds become the
activation front, and the activation front becomes the hypothesis candidate pool —
which is why 82% of hypotheses had a self-model or process node as an endpoint.

The structural-identity refactor changes this, and NOT OBVIOUSLY FOR THE BETTER.
Before it, fragmentation pinned each self-assessment at groundedness 1, so its
multiplier was 1.0 and a content node at groundedness 2 actually outranked it. The
enrichment bug was accidentally handicapping the self-model. The refactor lets
groundedness accumulate properly, which removes that handicap.

There is a counterweight: twelve near-identical self rows used to consume twelve
slots of the ANN prefilter pool with nearly the same embedding, crowding content
out of the candidate set; now they are one row. So the net effect is genuinely
ambiguous and has to be measured rather than argued.

WHAT IT REPORTS
---------------
Per run, over a set of queries drawn from the graph's own WORLD content (so the
question asked is "when the agent thinks about its domain, how much self-telemetry
gets pulled in?"):

  seed_self_share        fraction of returned seed slots that are self_* nodes
  cand_self_share        fraction of the ANN prefilter pool that is self_* — this
                         is where the crowding effect shows up
  self_share_unweighted  seed share with the groundedness factor REMOVED. The gap
                         between this and seed_self_share is the weighting's own
                         contribution, which is what a node-type weighting would
                         address.
  multiplier_ratio       median self multiplier / median world multiplier
  max_g / max_g_type     who owns the denominator

USAGE
-----
Read-only measurement (safe against any database, including production):

    python scripts/measure_self_model_seed_share.py --dsn "$DSN"

Before/after the back-fill. This WRITES (the back-fill archives and merges rows),
so it demands an explicit acknowledgement and must be pointed at a RESTORED COPY,
never at a live brain:

    python scripts/measure_self_model_seed_share.py --dsn "$DSN" \\
        --with-backfill --i-understand-this-writes

Output is JSON on stdout and a human summary on stderr, so it can be diffed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys

SELF_TYPES = (
    'self_observation', 'self_capability', 'self_limitation', 'self_state',
    'self_trend', 'self_coverage',
)


async def _graph_shape(conn) -> dict:
    """Groundedness distribution, and who owns the weighting denominator."""
    rows = await conn.fetch(
        """
        SELECT node_type, count(*) AS n,
               max(groundedness) AS max_g,
               percentile_disc(0.5) WITHIN GROUP (ORDER BY groundedness) AS median_g
        FROM symbol_nodes
        WHERE NOT archived
        GROUP BY node_type
        ORDER BY max_g DESC
        """)
    by_type = {r['node_type']: dict(n=r['n'], max_g=r['max_g'],
                                    median_g=r['median_g']) for r in rows}
    max_g = max((v['max_g'] for v in by_type.values()), default=0)
    owner = next((k for k, v in by_type.items() if v['max_g'] == max_g), None)

    def med(types):
        vals = [by_type[t]['median_g'] for t in types if t in by_type]
        return statistics.median(vals) if vals else None

    self_types = [t for t in by_type if t in SELF_TYPES]
    world_types = [t for t in by_type if t not in SELF_TYPES]
    return {
        'max_g': max_g,
        'max_g_type': owner,
        'max_g_is_self': owner in SELF_TYPES,
        'self_nodes': sum(by_type[t]['n'] for t in self_types),
        'world_nodes': sum(by_type[t]['n'] for t in world_types),
        'self_median_g': med(self_types),
        'world_median_g': med(world_types),
        'by_type': by_type,
    }


async def _queries(conn, n: int) -> list[tuple[str, list[float]]]:
    """Queries drawn from the graph's own WORLD content.

    Deliberately NOT self-model labels. The question is what happens when the
    agent thinks about its domain — a self-referential query pulling in
    self-telemetry would be correct behaviour, not the defect.

    Spread across the groundedness range rather than taking the top N, or the
    sample would consist of whatever already dominates.
    """
    rows = await conn.fetch(
        """
        WITH world AS (
            SELECT label, embedding, id,
                   ntile($1) OVER (ORDER BY groundedness DESC, id) AS bucket
            FROM symbol_nodes
            WHERE NOT archived AND embedding IS NOT NULL
              AND node_type <> ALL($2::text[])
        ),
        ranked AS (
            SELECT label, embedding, bucket,
                   row_number() OVER (PARTITION BY bucket ORDER BY id) AS rn
            FROM world
        )
        SELECT label, embedding FROM ranked WHERE rn = 1 ORDER BY bucket
        """, n, list(SELF_TYPES))
    return [(r['label'], json.loads(r['embedding'])) for r in rows]


async def _seed_once(conn, emb: list[float], top_k: int, cand_mult: int,
                     weighted: bool) -> tuple[list[str], list[str], list[float]]:
    """Reproduce find_seed_nodes' two stages, returning node types and multipliers.

    Reproduced here rather than calling the shipped function because the whole
    point is to compare WITH and WITHOUT the groundedness factor, which the
    shipped function does not expose. The weighted branch is kept
    character-for-character equivalent to activation.py's expression; a test
    asserts the two agree on ordering.
    """
    pool_size = max(top_k * cand_mult, top_k)
    order = ("(1 - c.cos_dist) * (1.0 + ln(GREATEST(c.groundedness, 1)) / ln(gs.max_g))"
             if weighted else "(1 - c.cos_dist)")
    rows = await conn.fetch(
        f"""
        WITH graph_stats AS (
            SELECT GREATEST(MAX(groundedness), 2) AS max_g
            FROM symbol_nodes WHERE NOT archived
        ),
        candidates AS (
            SELECT n.id, n.node_type, n.groundedness,
                   n.embedding <=> $1::vector AS cos_dist
            FROM symbol_nodes n
            WHERE NOT n.archived AND n.embedding IS NOT NULL
            ORDER BY n.embedding <=> $1::vector
            LIMIT $2
        )
        SELECT c.node_type, c.groundedness,
               (1.0 + ln(GREATEST(c.groundedness, 1)) / ln(gs.max_g)) AS multiplier,
               {order} AS score
        FROM candidates c, graph_stats gs
        ORDER BY score DESC
        """, json.dumps(emb), pool_size)
    cand_types = [r['node_type'] for r in rows]
    seed_types = cand_types[:top_k]
    mults = [(r['node_type'], float(r['multiplier'])) for r in rows]
    return seed_types, cand_types, mults


async def measure(conn, *, top_k: int, cand_mult: int, n_queries: int) -> dict:
    shape = await _graph_shape(conn)
    queries = await _queries(conn, n_queries)
    if not queries:
        return {'error': 'no world nodes with embeddings — nothing to query with',
                'shape': shape}

    per_query, self_mults, world_mults = [], [], []
    seed_self = seed_total = cand_self = cand_total = 0
    unw_self = unw_total = 0

    for label, emb in queries:
        seeds, cands, mults = await _seed_once(conn, emb, top_k, cand_mult, True)
        unw_seeds, _, _ = await _seed_once(conn, emb, top_k, cand_mult, False)

        s_self = sum(1 for t in seeds if t in SELF_TYPES)
        c_self = sum(1 for t in cands if t in SELF_TYPES)
        u_self = sum(1 for t in unw_seeds if t in SELF_TYPES)
        seed_self += s_self; seed_total += len(seeds)
        cand_self += c_self; cand_total += len(cands)
        unw_self += u_self; unw_total += len(unw_seeds)
        for t, m in mults:
            (self_mults if t in SELF_TYPES else world_mults).append(m)
        per_query.append({
            'query': label[:70],
            'seed_self': s_self, 'seeds': len(seeds),
            'seed_self_unweighted': u_self,
        })

    def share(a, b):
        return round(a / b, 4) if b else None

    self_med = statistics.median(self_mults) if self_mults else None
    world_med = statistics.median(world_mults) if world_mults else None
    return {
        'shape': shape,
        'queries': len(queries),
        'top_k': top_k,
        'seed_self_share': share(seed_self, seed_total),
        'cand_self_share': share(cand_self, cand_total),
        'self_share_unweighted': share(unw_self, unw_total),
        # How much of the seed share the groundedness factor is responsible for.
        'weighting_contribution': (
            round(share(seed_self, seed_total) - share(unw_self, unw_total), 4)
            if seed_total and unw_total else None),
        'self_multiplier_median': round(self_med, 4) if self_med else None,
        'world_multiplier_median': round(world_med, 4) if world_med else None,
        'multiplier_ratio': (round(self_med / world_med, 4)
                             if self_med and world_med else None),
        'per_query': per_query,
    }


def _summarise(tag: str, m: dict) -> str:
    if 'error' in m:
        return f"[{tag}] {m['error']}"
    s = m['shape']
    return "\n".join([
        f"[{tag}]",
        f"  graph          {s['self_nodes']} self / {s['world_nodes']} world nodes; "
        f"max_g={s['max_g']} owned by {s['max_g_type']}"
        f"{' (SELF)' if s['max_g_is_self'] else ''}",
        f"  median ground  self={s['self_median_g']}  world={s['world_median_g']}",
        f"  seed share     {m['seed_self_share']} self  "
        f"(unweighted {m['self_share_unweighted']}, "
        f"weighting adds {m['weighting_contribution']})",
        f"  cand share     {m['cand_self_share']} self   <- ANN pool crowding",
        f"  multiplier     self={m['self_multiplier_median']} "
        f"world={m['world_multiplier_median']} ratio={m['multiplier_ratio']}",
    ])


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dsn', required=True)
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--cand-mult', type=int, default=4)
    ap.add_argument('--queries', type=int, default=25)
    ap.add_argument('--with-backfill', action='store_true',
                    help='measure, run the identity back-fill, measure again')
    ap.add_argument('--i-understand-this-writes', action='store_true',
                    help='required with --with-backfill; use a RESTORED COPY')
    args = ap.parse_args()

    if args.with_backfill and not args.i_understand_this_writes:
        print("--with-backfill archives and merges rows. Point it at a restored "
              "copy and pass --i-understand-this-writes.", file=sys.stderr)
        return 2

    import asyncpg
    conn = await asyncpg.connect(args.dsn)
    try:
        out = {'mode': 'before_after' if args.with_backfill else 'measure'}
        before = await measure(conn, top_k=args.top_k, cand_mult=args.cand_mult,
                               n_queries=args.queries)
        out['before'] = before
        print(_summarise('before' if args.with_backfill else 'measured', before),
              file=sys.stderr)

        if args.with_backfill:
            sys.path.insert(0, 'src')
            from nmem_sym.self_model import backfill_structural_identity

            class _P:
                async def fetch(self, q, *a): return await conn.fetch(q, *a)
                async def fetchval(self, q, *a): return await conn.fetchval(q, *a)
                async def fetchrow(self, q, *a): return await conn.fetchrow(q, *a)
                async def execute(self, q, *a): return await conn.execute(q, *a)

                def acquire(self):
                    class _C:
                        async def __aenter__(_s): return conn
                        async def __aexit__(_s, *e): return False
                    return _C()

                async def release(self, c): return None

            out['backfill'] = await backfill_structural_identity(_P())
            print(f"[backfill] {out['backfill']}", file=sys.stderr)

            after = await measure(conn, top_k=args.top_k,
                                  cand_mult=args.cand_mult,
                                  n_queries=args.queries)
            out['after'] = after
            print(_summarise('after', after), file=sys.stderr)
            if 'error' not in before and 'error' not in after:
                d = round((after['seed_self_share'] or 0)
                          - (before['seed_self_share'] or 0), 4)
                verdict = ("WORSE — the refactor raised the self-model's share of "
                           "activation seeds" if d > 0 else
                           "better" if d < 0 else "unchanged")
                out['delta_seed_self_share'] = d
                print(f"\n[delta] seed_self_share {d:+} -> {verdict}", file=sys.stderr)

        print(json.dumps(out, indent=2, default=str))
        return 0
    finally:
        await conn.close()


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
