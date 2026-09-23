"""T018/PRED-003: the interventional do-operator retains the intervention's own downstream
effects and cuts backdoor confounders — restricted to causal edges.

Graph: U ->X (causal), X ->Y (causal), U ->W (causal). U and X are the seeds (they match the
query); Y and W are discovered by traversal. U is a backdoor CONFOUNDER (a causal parent of the
seed X); X is the intervention node.

  observe: U and X both propagate → Y (via X) AND W (via U) activate.
  do:      X keeps propagating (X->Y → Y activates — the OLD code wrongly dropped X, omitting Y);
           U is suppressed (U->W not credited to the intervention → W does NOT activate).

A non-causal seed→seed edge must NOT trigger suppression.
"""
import os
from types import SimpleNamespace

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym.activation import spread_activation, ActivationParams   # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres (pgvector)"),
    pytest.mark.asyncio,
]

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS symbol_edges CASCADE;
DROP TABLE IF EXISTS symbol_nodes CASCADE;
CREATE TABLE symbol_nodes (
    id BIGSERIAL PRIMARY KEY, label TEXT NOT NULL, node_type TEXT NOT NULL DEFAULT 'concept',
    firing_threshold FLOAT NOT NULL DEFAULT 0.01, salience FLOAT NOT NULL DEFAULT 1.0,
    groundedness FLOAT NOT NULL DEFAULT 1.0, archived BOOLEAN NOT NULL DEFAULT FALSE,
    embedding vector(384)
);
CREATE TABLE symbol_edges (
    id BIGSERIAL PRIMARY KEY, source_id BIGINT NOT NULL, target_id BIGINT NOT NULL,
    edge_type TEXT NOT NULL, weight FLOAT NOT NULL DEFAULT 1.0, ltp_score FLOAT NOT NULL DEFAULT 0.0,
    ltd_score FLOAT NOT NULL DEFAULT 0.0, myelinated BOOLEAN NOT NULL DEFAULT FALSE,
    confidence FLOAT NOT NULL DEFAULT 1.0, somatic_marker FLOAT, updated_at TIMESTAMPTZ DEFAULT NOW()
);
"""

_CAUSAL = frozenset({"causes"})


def _vec(*dims: int) -> str:
    hot = set(dims)
    return "[" + ",".join("1" if i in hot else "0" for i in range(384)) + "]"


def _params(interventional: bool) -> ActivationParams:
    # generous seeding/threshold so propagation is deterministic; causal filter like predict_causal.
    # `interventional` here toggles the TRUE do() isolation (do_operator) — what predict_causal sets.
    return ActivationParams(
        max_hops=3, decay_factor=0.85, threshold_scale=1.0,
        min_seed_similarity=0.5, seed_top_k=10,
        edge_type_filter=_CAUSAL, do_operator=interventional,
    )


@pytest_asyncio.fixture
async def graph_conn():
    conn = await asyncpg.connect(_DSN)
    await conn.execute(_SCHEMA)
    try:
        yield conn
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_edges CASCADE; "
                           "DROP TABLE IF EXISTS symbol_nodes CASCADE")
        await conn.close()


async def _node(conn, label, *dims, salience=1.0, groundedness=1.0) -> int:
    return await conn.fetchval(
        "INSERT INTO symbol_nodes (label, embedding, salience, groundedness) "
        "VALUES ($1, $2::vector, $3, $4) RETURNING id",
        label, _vec(*dims), salience, groundedness)


async def _edge(conn, s, t, etype="causes", weight=1.0):
    await conn.execute(
        "INSERT INTO symbol_edges (source_id, target_id, edge_type, weight) VALUES ($1, $2, $3, $4)",
        s, t, etype, weight)


async def _build(conn, u_x_edge_type="causes"):
    # X exactly matches the query (dim 0) → the TOP seed = the intervention. U is a two-hot vector
    # (dims 0,1) → cosine ≈ 0.71 to the query → still a seed but LESS similar than X, so it reads as
    # the confounder (a causal ancestor of X), not the intervention. Y, W are orthogonal → not seeds.
    x = await _node(conn, "X", 0)
    u = await _node(conn, "U", 0, 1)
    y = await _node(conn, "Y", 2)
    w = await _node(conn, "W", 3)
    await _edge(conn, u, x, u_x_edge_type)   # U → X (confounder → intervention node)
    await _edge(conn, x, y)                   # X → Y (the intervention's OWN effect)
    await _edge(conn, u, w)                   # U → W (the confounder's independent effect)
    return {"U": u, "X": x, "Y": y, "W": w}


async def _labels(conn, interventional):
    res = await spread_activation(conn, [1.0] + [0.0] * 383, "act", params=_params(interventional))
    return {n.label for n in res.activated_nodes}


async def _nodes(conn, interventional):
    res = await spread_activation(conn, [1.0] + [0.0] * 383, "act", params=_params(interventional))
    return {n.label: n for n in res.activated_nodes}


async def test_observe_activates_both_effects(graph_conn):
    await _build(graph_conn)
    labels = await _labels(graph_conn, interventional=False)
    assert {"U", "X", "Y", "W"} <= labels        # both U's and X's effects present in observation


async def test_do_retains_intervention_effect_and_cuts_confounder(graph_conn):
    ids = await _build(graph_conn)
    labels = await _labels(graph_conn, interventional=True)
    assert "Y" in labels, "do() dropped the intervention's OWN downstream effect (the PRED-003 bug)"
    assert "W" not in labels, "do() credited the backdoor confounder's independent effect to the intervention"
    assert "X" in labels and ids                  # intervention node itself retained


async def test_do_excludes_unrelated_seed_effects(graph_conn):
    """do(X) reports ONLY X's causal descendants. A parallel seed U (similar to the query but not
    caused by X) and its downstream W are not effects of the intervention → absent under do(X), even
    though observation shows them."""
    conn = graph_conn
    x = await _node(conn, "X", 0)          # intervention (top raw similarity)
    u = await _node(conn, "U", 0, 1)       # parallel seed, no causal relation to X
    y = await _node(conn, "Y", 2)          # X's causal effect
    w = await _node(conn, "W", 3)          # U's effect (not X's)
    await _edge(conn, x, y)                 # X → Y
    await _edge(conn, u, w)                 # U → W
    obs = await _labels(conn, interventional=False)
    assert {"U", "W", "X", "Y"} <= obs      # observation: both seeds' effects present
    do = await _labels(conn, interventional=True)
    assert "Y" in do and "X" in do
    assert "W" not in do, "an unrelated seed's effect leaked into do(X)"


async def test_do_keeps_intervention_with_seeded_mediator(graph_conn):
    """Codex P1 regression: a downstream mediator M that is ALSO seeded (X→M) must not cause the
    intervention X to be misclassified as a confounder — X stays the intervention (top seed) and
    keeps propagating its own effect Y. The naive 'suppress every seed with a seeded child' fix
    would drop X and lose Y."""
    conn = graph_conn
    # Adversarial: the mediator M has HIGHER salience/groundedness than the exact match X, so
    # activation gain (sim × salience × groundedness) would rank M first — the intervention MUST
    # still anchor on raw cosine (X). If it picked M, X (M's ancestor) would be suppressed and Y lost.
    x = await _node(conn, "X", 0, salience=0.5, groundedness=1.0)      # exact query match, low gain
    m = await _node(conn, "M", 0, 1, salience=2.0, groundedness=3.0)   # mediator, high gain
    y = await _node(conn, "Y", 2)                                       # discovered effect of X
    await _edge(conn, x, m)                   # X → M (both seeds)
    await _edge(conn, x, y)                   # X → Y (intervention's own effect)
    nodes = await _nodes(conn, interventional=True)
    assert "Y" in nodes, "intervention's own effect dropped — X was misclassified as a confounder"
    assert "M" in nodes
    # M must be REDERIVED through the intervention (path X→M), not kept as an independent hop-0 seed
    assert nodes["M"].path[0] == x and x in nodes["M"].path, "mediator not rebased onto the intervention path"
    assert nodes["M"].hop >= 1


async def test_do_suppresses_confounder_only_branch(graph_conn):
    """Confounder-only branch: U→X, U→V, V→W with U, V, X seeded (X = intervention). Suppressing
    only U leaves V propagating W — a 'do(X)' effect with NO causal path from X. The whole backdoor
    branch (U and its descendant V) must be suppressed, so W does NOT appear; X's own effect Y does."""
    conn = graph_conn
    x = await _node(conn, "X", 0)          # exact match → intervention
    u = await _node(conn, "U", 0, 1)       # confounder (seed)
    v = await _node(conn, "V", 0, 2)       # confounder-only branch node (seed), NOT reachable from X
    y = await _node(conn, "Y", 3)          # X's own downstream effect
    w = await _node(conn, "W", 4)          # V's downstream effect — a backdoor, must NOT surface
    await _edge(conn, u, x)                 # U → X
    await _edge(conn, u, v)                 # U → V
    await _edge(conn, v, w)                 # V → W (backdoor branch)
    await _edge(conn, x, y)                 # X → Y (genuine effect)
    labels = await _labels(conn, interventional=True)
    assert "Y" in labels
    assert "W" not in labels, "confounder-only branch leaked a false intervention effect"


async def test_do_anchor_survives_seed_truncation(graph_conn):
    """Finding-2 regression: the intervention anchors on RAW cosine via a DIRECT query, so an
    exact-match X (low groundedness) is chosen even when a crowd of higher-groundedness,
    lower-similarity nodes wins find_seed_nodes' groundedness-weighted top_k (seed_top_k=10) and
    would otherwise steal the anchor."""
    conn = graph_conn
    x = await _node(conn, "X", 0, groundedness=1.0)      # exact query match, low groundedness
    y = await _node(conn, "Y", 5)                          # X's causal effect
    for i in range(12):                                    # >top_k distractors, higher weighted score
        d = await _node(conn, f"D{i}", 0, 1, groundedness=5.0)
        de = await _node(conn, f"DE{i}", 6 + i)
        await _edge(conn, d, de)                            # each distractor's own effect
    await _edge(conn, x, y)                                # X → Y (the real intervention effect)
    labels = await _labels(conn, interventional=True)
    assert "Y" in labels, "intervention anchor was stolen by a high-groundedness distractor"
    assert not any(l.startswith("DE") for l in labels), "a distractor propagated as the intervention"


async def test_do_below_similarity_cutoff_is_empty(graph_conn):
    """The intervention anchor respects min_seed_similarity: if the closest node is below the cutoff
    (nothing the action is actually about), do() returns no effects rather than fabricating them for
    an unrelated anchor."""
    conn = graph_conn
    a = await _node(conn, "A", 100)               # orthogonal to the query (dim 0) → similarity ~0
    b = await _node(conn, "B", 101)
    await _edge(conn, a, b)
    labels = await _labels(conn, interventional=True)
    assert labels == set(), "do() seeded a sub-threshold, unrelated intervention"


async def test_do_mediator_not_rerooted_through_sibling_seed(graph_conn):
    """A mediator M with X→M (weak) and Z→M (strong), where Z is another seed, must be reached ONLY
    through the intervention X. Under isolation Z is not a propagation source, so a sub-threshold
    X→M leaves M (and its downstream N) absent — never re-rooted/activated via the stronger Z→M
    (which would store an effect not derived from do(X))."""
    conn = graph_conn
    x = await _node(conn, "X", 0)                 # intervention (top raw similarity)
    z = await _node(conn, "Z", 0, 1)              # sibling seed, not a cause of X
    m = await _node(conn, "M", 5)                 # mediator (not a seed)
    await _node(conn, "N", 6)                     # M's downstream effect
    n_id = await conn.fetchval("SELECT id FROM symbol_nodes WHERE label='N'")
    await _edge(conn, x, m, weight=0.001)         # X → M sub-threshold
    await _edge(conn, z, m, weight=1.0)           # Z → M strong (must NOT drive M under do(X))
    await _edge(conn, m, n_id)                    # M → N
    labels = await _labels(conn, interventional=True)
    assert "Z" not in labels, "a sibling seed propagated as if it were an intervention effect"
    assert "M" not in labels, "mediator activated via a sibling seed, not the (sub-threshold) intervention edge"
    assert "N" not in labels
