"""Real-DB tests for capability_canon.consolidate — drift-repair that merges functional-identity
duplicate canonicals into one survivor (LLM-adjudicated), sums seen_count, and re-points goal
source_ref capability tags so acquisition benefit aggregation stops fragmenting across synonyms.
Skips unless NMEM_SYM_TEST_DSN points at a throwaway Postgres.
"""
import json
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
from nmem_sym import capability_canon                     # noqa: E402
from nmem_sym import config as sym_config                 # noqa: E402
from nmem_sym import goals as goals_mod                   # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]
_A = "michelle"
_V1 = [1.0] + [0.0] * 383                                 # "repo/filesystem access" cluster
_V1B = [0.98, 0.02] + [0.0] * 382                         # ~cos 0.9997 to _V1 (a near variant)
_V2 = [0.0, 1.0] + [0.0] * 382                            # orthogonal (cos 0) — a different need


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=4)
    await p.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await p.execute("DROP TABLE IF EXISTS symbol_capability_canon CASCADE")
    await p.execute("DROP TABLE IF EXISTS symbol_goals CASCADE")
    await p.execute(capability_canon.SYMBOL_CAPABILITY_CANON_TABLE_SQL)
    await p.execute(goals_mod.GOALS_TABLE_SQL)
    capability_canon._table_ready = True
    try:
        yield p
    finally:
        capability_canon._table_ready = False
        await p.execute("DROP TABLE IF EXISTS symbol_capability_canon CASCADE")
        await p.execute("DROP TABLE IF EXISTS symbol_goals CASCADE")
        await p.close()


@pytest.fixture
def _on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "capability_acquisition_canonicalize", True)
    monkeypatch.setattr(sym_config.settings, "capability_acquisition_canon_consolidate", True)
    monkeypatch.setattr(sym_config.settings, "capability_acquisition_canon_llm", True)
    monkeypatch.setattr(sym_config.settings, "capability_acquisition_canon_llm_floor", 0.45)


async def _canon(pool, name, emb, seen, agent=_A):
    await pool.execute(
        "INSERT INTO symbol_capability_canon (agent_id, canonical, name_embedding, seen_count) "
        "VALUES ($1, $2, $3::vector, $4)", agent, name, json.dumps(emb), seen)


async def _acq_goal(pool, cap_needed, agent=_A):
    return await pool.fetchval(
        "INSERT INTO symbol_goals (objective, status, source_type, source_ref, owner_agent, "
        "created_at, updated_at) VALUES ($1,'failed','drive_intent',$2::jsonb,$3,NOW(),NOW()) "
        "RETURNING id",
        f"needs {cap_needed}", json.dumps({"capability_needed": cap_needed}), agent)


def _fake_adjudicate(same_names):
    """Return an _adjudicate stub that says a candidate is the SAME as the survivor iff the candidate
    name is in `same_names` (returns the survivor = candidates[0]); else None (NEW)."""
    async def _adj(name, candidates, **k):
        return candidates[0] if name in same_names else None
    return _adj


async def test_consolidate_merges_functional_identity(pool, _on, monkeypatch):
    # survivor (highest seen_count) + a near variant that the LLM says is the SAME + an orthogonal need
    await _canon(pool, "repo-access", _V1, seen=50)
    await _canon(pool, "filesystem-access-to-private-repositories", _V1B, seen=10)
    await _canon(pool, "email-access", _V2, seen=5)
    g = await _acq_goal(pool, "filesystem-access-to-private-repositories")
    monkeypatch.setattr(capability_canon, "_adjudicate",
                        _fake_adjudicate({"filesystem-access-to-private-repositories"}))
    n = await capability_canon.consolidate(pool, object(), backends=["http://x"], model="m")
    assert n == 1
    names = [r["canonical"] for r in await pool.fetch(
        "SELECT canonical FROM symbol_capability_canon ORDER BY canonical")]
    assert names == ["email-access", "repo-access"]           # variant merged away, orthogonal kept
    # seen_count folded into the survivor
    surv_seen = await pool.fetchval(
        "SELECT seen_count FROM symbol_capability_canon WHERE canonical='repo-access'")
    assert surv_seen == 60                                     # 50 + 10
    # the goal's capability_needed re-pointed to the survivor → benefit now aggregates
    assert await pool.fetchval(
        "SELECT source_ref->>'capability_needed' FROM symbol_goals WHERE id=$1", g) == "repo-access"


async def test_consolidate_reponts_need_keys_not_capability_key(pool, _on, monkeypatch):
    """Review F1: merge re-points capability_needed + for_capability (the canonical NEED), but must
    NOT touch source_ref.capability — on a workaround/chain-step goal that key is an owned descriptor
    or a prerequisite, a different namespace canon doesn't own."""
    await _canon(pool, "repo-access", _V1, seen=50)
    await _canon(pool, "repo-access-variant", _V1B, seen=10)
    # a goal where the loser string appears as the top-level NEED (should re-point) ...
    need_goal = await pool.fetchval(
        "INSERT INTO symbol_goals (objective, status, source_type, source_ref, owner_agent, "
        "created_at, updated_at) VALUES ('a','failed','drive_intent',$1::jsonb,$2,NOW(),NOW()) "
        "RETURNING id",
        json.dumps({"capability_needed": "repo-access-variant",
                    "for_capability": "repo-access-variant"}), _A)
    # ... and a workaround goal where the SAME string is source_ref.capability (an owned descriptor)
    wa_goal = await pool.fetchval(
        "INSERT INTO symbol_goals (objective, status, source_type, source_ref, owner_agent, "
        "created_at, updated_at) VALUES ('b','pending','workaround',$1::jsonb,$2,NOW(),NOW()) "
        "RETURNING id",
        json.dumps({"capability": "repo-access-variant"}), _A)
    monkeypatch.setattr(capability_canon, "_adjudicate", _fake_adjudicate({"repo-access-variant"}))
    assert await capability_canon.consolidate(pool, object(), backends=["http://x"], model="m") == 1
    sr_need = json.loads(await pool.fetchval("SELECT source_ref::text FROM symbol_goals WHERE id=$1", need_goal))
    assert sr_need["capability_needed"] == "repo-access" and sr_need["for_capability"] == "repo-access"
    sr_wa = json.loads(await pool.fetchval("SELECT source_ref::text FROM symbol_goals WHERE id=$1", wa_goal))
    assert sr_wa["capability"] == "repo-access-variant"        # untouched — different namespace


async def test_consolidate_skips_empty_agent_in_autosweep(pool, _on, monkeypatch):
    """Review F3: the agent_id=None sweep skips the '' (unowned) bucket, since a '' merge would
    re-point every agent's goals. An '' consolidation must be explicitly requested."""
    await _canon(pool, "repo-access", _V1, seen=50, agent="")
    await _canon(pool, "repo-access-variant", _V1B, seen=10, agent="")
    monkeypatch.setattr(capability_canon, "_adjudicate", _fake_adjudicate({"repo-access-variant"}))
    assert await capability_canon.consolidate(pool, object(), backends=["http://x"], model="m") == 0
    assert await pool.fetchval("SELECT COUNT(*) FROM symbol_capability_canon") == 2  # untouched


async def test_consolidate_keeps_llm_rejected_distinct(pool, _on, monkeypatch):
    # a cosine-near candidate the LLM says is DIFFERENT must NOT merge (read vs write etc.)
    await _canon(pool, "repo-read-access", _V1, seen=50)
    await _canon(pool, "repo-write-access", _V1B, seen=10)    # near, but LLM says NEW
    monkeypatch.setattr(capability_canon, "_adjudicate", _fake_adjudicate(set()))
    n = await capability_canon.consolidate(pool, object(), backends=["http://x"], model="m")
    assert n == 0
    cnt = await pool.fetchval("SELECT COUNT(*) FROM symbol_capability_canon")
    assert cnt == 2                                            # both survive


async def test_consolidate_never_merges_across_agents(pool, _on, monkeypatch):
    await _canon(pool, "repo-access", _V1, seen=50, agent="alice")
    await _canon(pool, "repo-access-variant", _V1B, seen=10, agent="bob")
    monkeypatch.setattr(capability_canon, "_adjudicate",
                        _fake_adjudicate({"repo-access-variant"}))
    n = await capability_canon.consolidate(pool, object(), backends=["http://x"], model="m")
    assert n == 0                                              # different agents → separate clusters
    assert await pool.fetchval("SELECT COUNT(*) FROM symbol_capability_canon") == 2


async def test_consolidate_bounded_per_cycle(pool, _on, monkeypatch):
    await _canon(pool, "repo-access", _V1, seen=50)
    for i in range(4):
        await _canon(pool, f"repo-access-variant-{i}", _V1B, seen=1)
    monkeypatch.setattr(capability_canon, "_adjudicate",
                        _fake_adjudicate({f"repo-access-variant-{i}" for i in range(4)}))
    n = await capability_canon.consolidate(pool, object(), backends=["http://x"], model="m",
                                           max_per_cycle=2)
    assert n == 2                                              # capped
    assert await pool.fetchval("SELECT COUNT(*) FROM symbol_capability_canon") == 3   # 5 - 2


async def test_consolidate_inert_when_flag_off(pool, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "capability_acquisition_canonicalize", True)
    monkeypatch.setattr(sym_config.settings, "capability_acquisition_canon_consolidate", False)
    monkeypatch.setattr(sym_config.settings, "capability_acquisition_canon_llm", True)
    await _canon(pool, "repo-access", _V1, seen=50)
    await _canon(pool, "repo-access-variant", _V1B, seen=10)
    n = await capability_canon.consolidate(pool, object(), backends=["http://x"], model="m")
    assert n == 0
    assert await pool.fetchval("SELECT COUNT(*) FROM symbol_capability_canon") == 2


async def test_consolidate_inert_without_backend(pool, _on):
    await _canon(pool, "repo-access", _V1, seen=50)
    await _canon(pool, "repo-access-variant", _V1B, seen=10)
    n = await capability_canon.consolidate(pool, object(), backends=None, model="m")
    assert n == 0                                              # LLM-arbitrated only; no backend → skip
