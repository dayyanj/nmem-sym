"""Extraction-integrity cluster (T020/T021/T022).

T020 — a transient extraction failure (LLM outage / parse error → empty result) must NOT mark the
       source memory extracted, or the sweep skips it forever (permanent knowledge hole).
T021 — an existing/cached node re-mentioned by a new memory must receive that new source evidence
       (groundedness + source_ids), not stay frozen at its first source.
T022 — after an entity merge, new facts must not attach to the archived (dead) node; they resolve to
       the live SURVIVOR via metadata.merged_into (activation filters WHERE NOT archived).
"""
import json
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, extract


# ── T022: _build_node_cache (pure) ──────────────────────────────────────────

def _row(id, label, node_type="entity", *, archived=False, merged_into=None):
    return {"id": id, "normalized_label": label, "node_type": node_type,
            "archived": archived, "merged_into": merged_into}


def test_live_node_owns_its_key():
    cache, aliases = extract._build_node_cache([_row(1, "metformin")])
    assert cache == {"metformin:entity": 1}
    assert aliases == 0


def test_archived_node_is_excluded_when_no_alias_pointer():
    # legacy merge (archived, no merged_into) → key unclaimed → later cache miss makes a fresh node
    cache, aliases = extract._build_node_cache([_row(9, "metformin", archived=True)])
    assert cache == {}
    assert aliases == 0


def test_merged_away_label_resolves_to_live_survivor():
    # node 9 ("metformin") was merged INTO live node 1 ("glucophage")
    rows = [_row(1, "glucophage"), _row(9, "metformin", archived=True, merged_into=1)]
    cache, aliases = extract._build_node_cache(rows)
    assert cache["glucophage:entity"] == 1
    assert cache["metformin:entity"] == 1     # a new "metformin" fact lands on the survivor, not a dup
    assert aliases == 1


def test_alias_chain_follows_to_the_final_live_node():
    # A(2) → B(3) → C(1, live). A's label must resolve all the way to C.
    rows = [
        _row(1, "c-live"),
        _row(2, "a-old", archived=True, merged_into=3),
        _row(3, "b-mid", archived=True, merged_into=1),
    ]
    cache, aliases = extract._build_node_cache(rows)
    assert cache["a-old:entity"] == 1
    assert cache["b-mid:entity"] == 1
    assert aliases == 2


def test_live_node_wins_over_an_alias_for_the_same_key():
    # a live node already carries "metformin" (e.g. a post-merge duplicate) → it wins; no alias applied
    rows = [
        _row(5, "metformin"),                                     # live
        _row(9, "metformin", archived=True, merged_into=1),       # archived alias for same key
        _row(1, "glucophage"),
    ]
    cache, aliases = extract._build_node_cache(rows)
    assert cache["metformin:entity"] == 5      # live wins
    assert aliases == 0


def test_survivor_that_is_not_live_is_not_cached():
    # merged_into points to an archived node with no onward pointer → unresolvable → key unclaimed
    rows = [_row(9, "metformin", archived=True, merged_into=1),
            _row(1, "dead-survivor", archived=True, merged_into=None)]
    cache, aliases = extract._build_node_cache(rows)
    assert "metformin:entity" not in cache
    assert aliases == 0


def test_alias_cycle_is_guarded():
    # A→B, B→A (pathological) must not loop forever; neither resolves to a live node
    rows = [_row(1, "a", archived=True, merged_into=2),
            _row(2, "b", archived=True, merged_into=1)]
    cache, aliases = extract._build_node_cache(rows)
    assert cache == {}
    assert aliases == 0


# ── T020: the ok flag distinguishes failure from genuine-empty ───────────────

def _fake_client(content: str):
    """httpx-shaped mock whose LLM message content is exactly `content`."""
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    client = MagicMock()
    client.post = AsyncMock(return_value=resp)
    return client


@pytest.mark.asyncio
async def test_genuine_empty_is_ok_true():
    client = _fake_client(json.dumps({"triples": []}))
    triples, rejected, ok = await extract._extract_from_prompt(
        client, "prompt", 1, "http://x", "m", config.DEFAULT_EDGE_TYPES)
    assert triples == [] and rejected == []
    assert ok is True          # nothing to extract ≠ failure → the caller SHOULD mark it done


@pytest.mark.asyncio
async def test_parse_failure_is_ok_false():
    client = _fake_client("this is not json{{")
    triples, rejected, ok = await extract._extract_from_prompt(
        client, "prompt", 1, "http://x", "m", config.DEFAULT_EDGE_TYPES)
    assert triples == [] and rejected == []
    assert ok is False         # transient/parse failure → retry, do NOT mark extracted


@pytest.mark.asyncio
async def test_wrong_shape_is_ok_false():
    client = _fake_client(json.dumps(["not", "a", "dict"]))
    _, _, ok = await extract._extract_from_prompt(
        client, "prompt", 1, "http://x", "m", config.DEFAULT_EDGE_TYPES)
    assert ok is False


@pytest.mark.asyncio
async def test_llm_exception_is_ok_false():
    client = MagicMock()
    client.post = AsyncMock(side_effect=RuntimeError("backend down"))
    _, _, ok = await extract._extract_from_prompt(
        client, "prompt", 1, "http://x", "m", config.DEFAULT_EDGE_TYPES)
    assert ok is False


@pytest.mark.asyncio
async def test_multiturn_aggregate_ok_is_and_of_chunks(monkeypatch):
    """extract_triples_llm's aggregate ok is False iff ANY chunk failed."""
    monkeypatch.setattr(config.settings, "extract_multi_turn_enabled", True)
    monkeypatch.setattr(config.settings, "extract_chunk_threshold_chars", 10)
    monkeypatch.setattr(config.settings, "extract_chunk_max_chars", 20)

    seq = [([], [], True), ([], [], False)]   # chunk 1 ok, chunk 2 failed

    async def fake_prompt(*a, **k):
        return seq.pop(0)

    monkeypatch.setattr(extract, "_extract_from_prompt", fake_prompt)
    content = "para one.\n\npara two is also long enough to be its own chunk here."
    _, _, ok = await extract.extract_triples_llm(
        MagicMock(), content, 1, "http://x", edge_types={"causes"}, model="m")
    assert ok is False


# ── T020/codex: an incomplete extraction persists NOTHING (no double-count on retry) ──

def _extraction_log_inserts(execute_mock):
    return [c for c in execute_mock.await_args_list
            if "symbol_extraction_log" in str(c.args[0]) and "INSERT" in str(c.args[0]).upper()]


def _fake_pool():
    from unittest.mock import AsyncMock, MagicMock
    pool = MagicMock()
    pool.execute = AsyncMock()
    pool.close = AsyncMock()
    entry = {"id": 7, "agent_id": "a", "content": "c", "key": "k"}

    async def fetch(sql, *args):
        return [] if "FROM symbol_nodes" in sql else [entry]     # empty graph; one unlogged entry

    pool.fetch = AsyncMock(side_effect=fetch)
    return pool


@pytest.mark.asyncio
async def test_incomplete_extraction_persists_nothing(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch
    pool = _fake_pool()
    triple = extract.Triple(subject_label="a", subject_type="entity", edge_type="related_to",
                            object_label="b", object_type="entity", confidence=0.8, source_ltm_id=7)
    up_node, add_src, up_edge = AsyncMock(return_value=1), AsyncMock(), AsyncMock(return_value=1)

    async def _create_pool(*a, **k):
        return pool

    with patch.object(extract.asyncpg, "create_pool", _create_pool), \
         patch.object(extract, "upsert_node", up_node), \
         patch.object(extract, "add_node_source", add_src), \
         patch.object(extract, "upsert_edge", up_edge), \
         patch.object(extract, "update_firing_thresholds", AsyncMock()), \
         patch.object(extract, "graph_stats", AsyncMock(return_value={"nodes": 0, "edges": 0, "archived": 0})), \
         patch.object(extract, "_extract_one", AsyncMock(return_value=([triple], [], False))):   # ok=False
        await extract.run_extraction(db_dsn="x", backends=["http://x"], embedder=MagicMock())

    # A hard failure persists NOTHING — no node/provenance/edge writes, and crucially NO log row
    # (so the sweep re-attempts it) — which together mean a retry cannot double-count evidence.
    assert up_node.await_count == 0
    assert add_src.await_count == 0
    assert up_edge.await_count == 0
    assert _extraction_log_inserts(pool.execute) == []


@pytest.mark.asyncio
async def test_complete_extraction_persists_once_and_logs(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch
    pool = _fake_pool()
    triple = extract.Triple(subject_label="a", subject_type="entity", edge_type="related_to",
                            object_label="b", object_type="entity", confidence=0.8, source_ltm_id=7)
    up_node, up_edge = AsyncMock(return_value=1), AsyncMock(return_value=1)

    async def _create_pool(*a, **k):
        return pool

    with patch.object(extract.asyncpg, "create_pool", _create_pool), \
         patch.object(extract, "upsert_node", up_node), \
         patch.object(extract, "upsert_edge", up_edge), \
         patch.object(extract, "_find_opposing_edge", AsyncMock(return_value=None)), \
         patch.object(extract, "drive_emit", AsyncMock()), \
         patch.object(extract, "viz_emit", AsyncMock()), \
         patch.object(extract, "update_firing_thresholds", AsyncMock()), \
         patch.object(extract, "graph_stats", AsyncMock(return_value={"nodes": 2, "edges": 1, "archived": 0})), \
         patch.object(extract, "_extract_one", AsyncMock(return_value=([triple], [], True))):    # ok=True
        await extract.run_extraction(db_dsn="x", backends=["http://x"], embedder=MagicMock())

    # A clean run persists exactly once: both endpoints created (cache misses on the empty graph),
    # one edge, and the extraction-log row written so the sweep won't re-attempt it.
    assert up_node.await_count == 2
    assert up_edge.await_count == 1
    assert len(_extraction_log_inserts(pool.execute)) == 1


# ── T021: add_node_source records new provenance (DB-gated) ──────────────────

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")


@pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres")
@pytest.mark.asyncio
async def test_add_node_source_credits_new_provenance():
    import asyncpg
    from nmem_sym.graph import add_node_source

    conn = await asyncpg.connect(_DSN)
    try:
        await conn.execute("""
            DROP TABLE IF EXISTS _t021_nodes;
            CREATE TABLE _t021_nodes (
                id BIGSERIAL PRIMARY KEY,
                groundedness INT NOT NULL DEFAULT 1,
                source_ids JSONB NOT NULL DEFAULT '[]',
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)
        # add_node_source targets `symbol_nodes` by name — use a session-local view alias so we can
        # run against a throwaway table without touching a real graph.
        await conn.execute("CREATE OR REPLACE TEMP VIEW symbol_nodes AS SELECT * FROM _t021_nodes;")
        nid = await conn.fetchval(
            "INSERT INTO _t021_nodes (groundedness, source_ids) "
            "VALUES (1, '[{\"tier\":\"ltm\",\"id\":100}]'::jsonb) RETURNING id")

        await add_node_source(conn, nid, 200, agent_id="michelle")
        await add_node_source(conn, nid, 300)

        row = await conn.fetchrow("SELECT groundedness, source_ids FROM _t021_nodes WHERE id=$1", nid)
        assert row["groundedness"] == 3                      # 1 + two new sources
        ids = {s["id"] for s in json.loads(row["source_ids"])}
        assert ids == {100, 200, 300}                        # every source memory recorded

        # codex: idempotent per source memory — re-extraction (extract(entry_ids=...) bypasses the
        # log) must NOT double-credit. Re-crediting 200 (already present, even w/o the agent field in
        # the dedup key) and 100 is a no-op.
        await add_node_source(conn, nid, 200)                # already recorded (with agent) → no-op
        await add_node_source(conn, nid, 100)                # the original source → no-op
        row2 = await conn.fetchrow("SELECT groundedness, source_ids FROM _t021_nodes WHERE id=$1", nid)
        assert row2["groundedness"] == 3                     # unchanged — no manufactured evidence
        assert {s["id"] for s in json.loads(row2["source_ids"])} == {100, 200, 300}
    finally:
        await conn.execute("DROP VIEW IF EXISTS symbol_nodes; DROP TABLE IF EXISTS _t021_nodes;")
        await conn.close()
