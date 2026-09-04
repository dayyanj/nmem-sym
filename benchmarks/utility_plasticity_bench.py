"""A2 — utility-weighted plasticity: falsifiable benchmark.

CLAIM (locked with the user): utility-weighted procedure plasticity improves
task-success versus epistemic-only reinforcement.

This is a *mechanism-level*, vLLM-free benchmark that exercises the REAL A2 code
path — nmem_sym.procedural.reward_procedures and find_matching_procedures — against
a live Postgres (the ranking + reward EWMA are SQL, so a faithful test needs the
DB). It isolates the one thing A2 changes: whether the system can come to prefer
procedures that have actually achieved goals.

SETUP
  N "situations" (queries). Each has M candidate procedures that share an IDENTICAL
  trigger embedding (cosine similarity is a perfect tie — similarity alone cannot
  pick the winner). Exactly ONE candidate per situation is *effective*: when chosen,
  its action achieves the goal with probability P_GOOD; the M-1 decoys with P_BAD.
  The effective id is randomised so neither arm can win by tie-break luck.

LOOP (identical for both arms; epsilon-greedy so the effective procedure can be
discovered):
  each episode, for each situation:
    - with prob EPSILON pick a random candidate (explore), else pick
      find_matching_procedures(top=1) (exploit)
    - "execute": achieved = rand < (P_GOOD if effective else P_BAD)
    - on achievement in the UTILITY arm, call reward_procedures([chosen], 1.0)

ARMS
  epistemic  — NMEM_SYM_UTILITY_PLASTICITY=0: reward is ignored by ranking and no
               reward is written → exploit selection is a similarity tie → cannot
               concentrate on the effective procedure.
  utility    — =1: achieving a goal rewards the chosen procedure; its rising reward
               EWMA makes find() prefer it → success climbs.

PASS if the utility arm's final-window success rate exceeds the epistemic arm's by
at least MARGIN. Otherwise the claim FAILS for this configuration.

Run (nmem-sym venv):
  NMEM_SYM_BENCH_DSN=postgresql://nmem:nmem@127.0.0.1:5433/nmem \
    python -m benchmarks.utility_plasticity_bench
"""
import argparse
import asyncio
import os
import random

import asyncpg

# Toggle the feature flag BEFORE find()/reward() read it (module attributes read at
# call time — the same mechanism the unit tests monkeypatch).
import nmem_sym.config as C
from nmem_sym.procedural import (
    PROCEDURES_TABLE_SQL,
    COMPOSABILITY_MIGRATION_SQL,
    REWARD_MIGRATION_SQL,
    reward_procedures,
    find_matching_procedures,
)

DIM = 384


def _vec(rng: random.Random) -> list[float]:
    """A random embedding. Distinct situations are near-orthogonal (sim ~0), so a
    situation's candidates (which SHARE their vector) are the only matches."""
    return [rng.gauss(0.0, 1.0) for _ in range(DIM)]


async def _seed(conn, rng: random.Random):
    """(Re)seed a fresh procedure population.

    Returns (effective, vectors, candidates):
      effective[s]  -> the id of situation s's effective procedure
      vectors[s]    -> the shared query embedding (list[float]) for find()
      candidates[s] -> all candidate ids for situation s (for exploration picks)
    """
    await conn.execute("TRUNCATE symbol_procedures RESTART IDENTITY")
    effective, vectors, candidates = {}, {}, {}
    for s in range(ARGS.situations):
        vec = _vec(rng)
        vec_lit = "[" + ",".join(repr(x) for x in vec) + "]"
        ids = []
        for m in range(ARGS.candidates):
            pid = await conn.fetchval(
                """
                INSERT INTO symbol_procedures
                    (name, description, trigger_description, trigger_embedding,
                     edge_type_sequence, node_type_sequence, status)
                VALUES ($1, '', $2, $3::vector, '[]'::jsonb, '[]'::jsonb, 'active')
                RETURNING id
                """,
                f"s{s}_m{m}", f"situation {s}", vec_lit,
            )
            ids.append(pid)
        effective[s] = rng.choice(ids)      # random id → no tie-break luck
        vectors[s] = vec
        candidates[s] = ids
    return effective, vectors, candidates


async def _run_arm(conn, *, utility: bool, rng: random.Random) -> list[float]:
    """Run one arm; return per-episode success rate across situations."""
    C.UTILITY_PLASTICITY_ENABLED = utility
    effective, vectors, candidates = await _seed(conn, rng)

    curve: list[float] = []
    for _ep in range(ARGS.episodes):
        achieved = 0
        for s in range(ARGS.situations):
            if rng.random() < ARGS.epsilon:
                chosen = rng.choice(candidates[s])                    # explore
            else:
                procs = await find_matching_procedures(conn, vectors[s], limit=1)
                chosen = procs[0].id if procs else rng.choice(candidates[s])
            p = ARGS.p_good if chosen == effective[s] else ARGS.p_bad
            hit = rng.random() < p
            if hit:
                achieved += 1
            if utility:
                # Model the goal outcome for the chosen procedure: achievement is a
                # success credit (utility 1.0); a miss is a failed trial (utility
                # 0.0). Recording BOTH is what makes `reward` track the achievement
                # RATE, so greedy retrieval can't lock onto a lucky procedure.
                await reward_procedures(conn, [chosen],
                                        utility=1.0 if hit else 0.0, success=hit)
        curve.append(achieved / ARGS.situations)
    return curve


async def main() -> int:
    dsn = os.environ.get("NMEM_SYM_BENCH_DSN",
                         "postgresql://nmem:nmem@127.0.0.1:5433/nmem")
    bench_db = "a2_util_bench"
    base = dsn.rsplit("/", 1)[0]

    admin = await asyncpg.connect(dsn)
    await admin.execute(f'DROP DATABASE IF EXISTS {bench_db}')
    await admin.execute(f'CREATE DATABASE {bench_db}')
    await admin.close()

    conn = await asyncpg.connect(f"{base}/{bench_db}")
    try:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(PROCEDURES_TABLE_SQL)
        await conn.execute(COMPOSABILITY_MIGRATION_SQL)
        await conn.execute(REWARD_MIGRATION_SQL)

        # Same seed for both arms → identical situations + effective assignment, so
        # the only difference between the arms is the plasticity flag.
        epi = await _run_arm(conn, utility=False, rng=random.Random(ARGS.seed))
        uti = await _run_arm(conn, utility=True, rng=random.Random(ARGS.seed))
    finally:
        await conn.close()
        admin = await asyncpg.connect(dsn)
        await admin.execute(f'DROP DATABASE IF EXISTS {bench_db}')
        await admin.close()

    w = max(1, ARGS.episodes // 5)          # final-window average
    epi_final = sum(epi[-w:]) / w
    uti_final = sum(uti[-w:]) / w
    margin = uti_final - epi_final

    print("\n=== A2 utility-weighted plasticity benchmark ===")
    print(f"situations={ARGS.situations} candidates={ARGS.candidates} "
          f"episodes={ARGS.episodes} epsilon={ARGS.epsilon} "
          f"p_good={ARGS.p_good} p_bad={ARGS.p_bad} seed={ARGS.seed}")
    print(f"{'ep':>4} {'epistemic':>10} {'utility':>10}")
    step = max(1, ARGS.episodes // 10)
    for i in range(0, ARGS.episodes, step):
        print(f"{i:>4} {epi[i]:>10.3f} {uti[i]:>10.3f}")
    print(f"{'end':>4} {epi[-1]:>10.3f} {uti[-1]:>10.3f}")
    print(f"\nfinal-window({w}) success:  epistemic={epi_final:.3f}  "
          f"utility={uti_final:.3f}  margin=+{margin:.3f}")
    verdict = "PASS" if margin >= ARGS.margin else "FAIL"
    print(f"claim (utility - epistemic >= {ARGS.margin}): {verdict}")
    return 0 if verdict == "PASS" else 1


def _parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--situations", type=int, default=40)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--p-good", dest="p_good", type=float, default=0.9)
    ap.add_argument("--p-bad", dest="p_bad", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7)
    return ap.parse_args()


if __name__ == "__main__":
    ARGS = _parse()
    raise SystemExit(asyncio.run(main()))
