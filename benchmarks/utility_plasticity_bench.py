"""A2 — utility-weighted plasticity: falsifiable benchmark.

CLAIM (locked with the user): utility-weighted procedure plasticity improves
task-success versus epistemic-only reinforcement.

This exercises the REAL A2 code path — nmem_sym.procedural.reward_procedures and
find_matching_procedures — against a live Postgres (the ranking + reward EWMA are SQL,
so a faithful test needs the DB). Two embedding modes:

  --embeddings synthetic  (default) : each situation's candidate procedures share an
      IDENTICAL random vector (similarity is a perfect tie), so reward is the only
      signal that can separate them. Proves the plumbing.

  --embeddings real                 : candidate procedures carry REAL
      sentence-transformer embeddings (graded, noisy similarity), and which candidate
      is *effective* is INDEPENDENT of similarity. This is the harder, more honest
      test: similarity is now a genuine competing signal, and the question is whether
      reward-ranking (reward before similarity in find()) overrides a misleading
      similarity order. Each situation's candidate set is isolated (only its M rows in
      the table) so find() is scoped to a matched set — no cross-situation artifacts.

Both modes run the same epsilon-greedy loop: select (explore or find-top) → execute
(effective procedure succeeds with p_good, decoys with p_bad) → record the outcome
(success credit / failed trial) so reward tracks the achievement RATE.

ARMS: epistemic (NMEM_SYM_UTILITY_PLASTICITY=0, similarity-ranked) vs utility (=1,
reward-ranked). PASS if the utility arm's final-window success exceeds epistemic's by
>= MARGIN.

Run (nmem-sym venv):
  NMEM_SYM_BENCH_DSN=postgresql://nmem:nmem@127.0.0.1:5433/nmem \
    python -m benchmarks.utility_plasticity_bench --embeddings real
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
    COMPOSABILITY_MIGRATION_SQL,
    PROCEDURES_TABLE_SQL,
    REWARD_MIGRATION_SQL,
    find_matching_procedures,
    reward_procedures,
)

DIM = 384

# ── Real-embedding corpus ────────────────────────────────────────
# Distinct incident topics + approach phrasings. A situation's candidates are M
# different approaches to the SAME topic — all genuinely similar to the query, with
# graded (real) similarity from the approach wording.
_TOPICS = [
    "a database connection timeout", "a failed production deploy", "a memory leak",
    "an authentication failure", "a slow API endpoint", "a disk running out of space",
    "a flaky integration test", "a message queue backlog", "a cache stampede",
    "a TLS certificate expiry", "a DNS resolution error", "a race condition",
    "a corrupted migration", "an out-of-memory crash", "a rate-limit breach",
    "a stuck background job", "a permission-denied error", "a data inconsistency",
    "a webhook delivery failure", "a broken CI pipeline", "a leaking file handle",
    "a deadlock in the scheduler", "a misconfigured load balancer", "a 500 error spike",
    "a replication lag", "an expired API token", "a null-pointer exception",
    "a timezone bug", "a rounding error in billing", "a session fixation issue",
    "a CORS misconfiguration", "an infinite redirect loop", "a throttled downstream",
    "a schema drift", "a hot partition", "a clock skew", "a zombie process",
    "a config reload failure", "a secret rotation error", "a slow cold start",
    "a duplicate charge", "a lost update", "a phantom read", "a connection pool exhaustion",
    "a garbage-collection pause", "a log flood", "a metric gap", "a failing healthcheck",
    "a stale feature flag", "a broken idempotency key",
]
_APPROACHES = [
    "inspect the logs", "restart the service", "check the configuration",
    "roll back the change", "scale up the resources", "add a retry with backoff",
    "trace the request path", "review recent commits", "increase the timeout",
    "clear and warm the cache",
]

_EMBEDDER = None


def _embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer(C.settings.embed_model, device="cpu")
    return _EMBEDDER


def _vec_lit(vec) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


# ── Synthetic mode (tie similarity) ──────────────────────────────

def _synth_vec(rng: random.Random) -> list[float]:
    return [rng.gauss(0.0, 1.0) for _ in range(DIM)]


async def _seed_synthetic(conn, rng: random.Random):
    """All situations coexist; each situation's M candidates share one random vector
    (a perfect similarity tie). Returns (effective, vectors, candidates)."""
    await conn.execute("TRUNCATE symbol_procedures RESTART IDENTITY")
    effective, vectors, candidates = {}, {}, {}
    for s in range(ARGS.situations):
        vec = _synth_vec(rng)
        ids = []
        for m in range(ARGS.candidates):
            pid = await conn.fetchval(
                "INSERT INTO symbol_procedures (name, description, trigger_description,"
                " trigger_embedding, edge_type_sequence, node_type_sequence, status)"
                " VALUES ($1, '', $2, $3::vector, '[]'::jsonb, '[]'::jsonb, 'active')"
                " RETURNING id",
                f"s{s}_m{m}", f"situation {s}", _vec_lit(vec))
            ids.append(pid)
        effective[s] = rng.choice(ids)
        vectors[s] = vec
        candidates[s] = ids
    return effective, vectors, candidates


async def _run_arm_synthetic(conn, *, utility: bool, rng: random.Random) -> list[float]:
    C.settings.utility_plasticity_enabled = utility
    effective, vectors, candidates = await _seed_synthetic(conn, rng)
    curve: list[float] = []
    for _ep in range(ARGS.episodes):
        achieved = 0
        for s in range(ARGS.situations):
            chosen = await _select(conn, vectors[s], candidates[s], rng)
            hit = await _execute_and_record(conn, chosen, effective[s], utility, rng)
            achieved += hit
        curve.append(achieved / ARGS.situations)
    return curve


# ── Real mode (graded similarity, per-situation isolation) ───────

def _build_real_situations(rng: random.Random):
    """Precompute (query_vec, [candidate_vecs], effective_idx) per situation with REAL
    embeddings. Effective is chosen independent of similarity."""
    embedder = _embedder()
    n = min(ARGS.situations, len(_TOPICS))
    if ARGS.candidates > len(_APPROACHES):
        raise SystemExit(f"real mode: --candidates must be <= {len(_APPROACHES)}")
    data = []
    for s in range(n):
        topic = _TOPICS[s]
        query = f"how do I handle {topic}?"
        approaches = rng.sample(_APPROACHES, ARGS.candidates)
        cand_texts = [f"{a} to resolve {topic}" for a in approaches]
        query_vec = embedder.encode(query).tolist()
        cand_vecs = [embedder.encode(t).tolist() for t in cand_texts]
        data.append((query_vec, cand_vecs, rng.randrange(ARGS.candidates)))
    return data


async def _run_arm_real(conn, situations, *, utility: bool, rng: random.Random) -> list[float]:
    """Per-situation isolation: for each situation, only its M candidates are in the
    table, so find() is scoped to a matched set with graded real similarity."""
    C.settings.utility_plasticity_enabled = utility
    per_ep = [0.0] * ARGS.episodes
    for query_vec, cand_vecs, eff_idx in situations:
        await conn.execute("TRUNCATE symbol_procedures RESTART IDENTITY")
        ids = []
        for m, cv in enumerate(cand_vecs):
            pid = await conn.fetchval(
                "INSERT INTO symbol_procedures (name, description, trigger_description,"
                " trigger_embedding, edge_type_sequence, node_type_sequence, status)"
                " VALUES ($1, '', $2, $3::vector, '[]'::jsonb, '[]'::jsonb, 'active')"
                " RETURNING id",
                f"cand{m}", "candidate", _vec_lit(cv))
            ids.append(pid)
        effective = ids[eff_idx]
        for ep in range(ARGS.episodes):
            chosen = await _select(conn, query_vec, ids, rng)
            hit = await _execute_and_record(conn, chosen, effective, utility, rng)
            per_ep[ep] += hit
    n = len(situations)
    return [x / n for x in per_ep]


# ── Shared select / execute ──────────────────────────────────────

async def _select(conn, query_vec, candidate_ids, rng: random.Random) -> int:
    if rng.random() < ARGS.epsilon:
        return rng.choice(candidate_ids)                          # explore
    procs = await find_matching_procedures(conn, query_vec, limit=1)
    return procs[0].id if procs else rng.choice(candidate_ids)    # exploit


async def _execute_and_record(conn, chosen, effective, utility: bool, rng) -> int:
    hit = rng.random() < (ARGS.p_good if chosen == effective else ARGS.p_bad)
    if utility:
        # achievement → success credit (utility 1.0); miss → failed trial (0.0), so
        # reward tracks the achievement RATE (greedy retrieval can't lock on luck).
        await reward_procedures(conn, [chosen], utility=1.0 if hit else 0.0, success=hit)
    return 1 if hit else 0


# ── Orchestration ────────────────────────────────────────────────

async def main() -> int:
    dsn = os.environ.get("NMEM_SYM_BENCH_DSN",
                         "postgresql://nmem:nmem@127.0.0.1:5433/nmem")
    bench_db = "a2_util_bench"
    base = dsn.rsplit("/", 1)[0]

    if ARGS.embeddings == "real":
        # Real texts are all somewhat similar; scope find() with a low threshold so
        # all M matched candidates are considered and reward/similarity ordering decide.
        C.settings.procedure_similarity_threshold = ARGS.similarity_threshold
        situations = _build_real_situations(random.Random(ARGS.seed))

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

        # Same seed for both arms → identical situations + effective assignment; only
        # the plasticity flag differs.
        if ARGS.embeddings == "real":
            epi = await _run_arm_real(conn, situations, utility=False,
                                      rng=random.Random(ARGS.seed))
            uti = await _run_arm_real(conn, situations, utility=True,
                                      rng=random.Random(ARGS.seed))
            n_sit = len(situations)
        else:
            epi = await _run_arm_synthetic(conn, utility=False, rng=random.Random(ARGS.seed))
            uti = await _run_arm_synthetic(conn, utility=True, rng=random.Random(ARGS.seed))
            n_sit = ARGS.situations
    finally:
        await conn.close()
        admin = await asyncpg.connect(dsn)
        await admin.execute(f'DROP DATABASE IF EXISTS {bench_db}')
        await admin.close()

    return _report(epi, uti, n_sit)


def _report(epi, uti, n_sit) -> int:
    w = max(1, ARGS.episodes // 5)
    epi_final = sum(epi[-w:]) / w
    uti_final = sum(uti[-w:]) / w
    margin = uti_final - epi_final

    print("\n=== A2 utility-weighted plasticity benchmark ===")
    print(f"embeddings={ARGS.embeddings} situations={n_sit} candidates={ARGS.candidates} "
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
    ap.add_argument("--embeddings", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--situations", type=int, default=40)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--p-good", dest="p_good", type=float, default=0.9)
    ap.add_argument("--p-bad", dest="p_bad", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--similarity-threshold", type=float, default=0.05,
                    help="find() threshold in real mode (low so matched candidates pass)")
    ap.add_argument("--seed", type=int, default=7)
    return ap.parse_args()


if __name__ == "__main__":
    ARGS = _parse()
    raise SystemExit(asyncio.run(main()))
