"""Phase C.3 — canonical capability-need identity (capability_canon.canonicalize), tiered:
Tier 1 cosine reuse (>= threshold), Tier 2 LLM adjudication (ambiguous band), Tier 3 register new.

Mock-pool tests of the DECISION logic; the pgvector cosine + the real LLM are exercised live.
"""
import pytest

from nmem_sym import capability_canon
from nmem_sym import config as scfg

pytestmark = pytest.mark.asyncio


class _Emb:
    def embed(self, t):
        return [0.1] * 384


class _Pool:
    def __init__(self, rows=None):
        self._rows = rows or []          # [{"canonical":..., "sim":...}, ...] nearest-first
        self.execs = []

    async def execute(self, sql, *a):
        self.execs.append((sql, a))

    async def fetch(self, sql, *a):
        return self._rows if "SELECT canonical" in sql else []


def _inserted(pool):
    return any("INSERT INTO symbol_capability_canon" in s for s, _ in pool.execs)


def _bumped(pool):
    return any("UPDATE symbol_capability_canon" in s and "seen_count" in s for s, _ in pool.execs)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(capability_canon, "_table_ready", False)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canonicalize", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canon_threshold", 0.85)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canon_llm", False)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canon_llm_floor", 0.6)


async def _call(pool, name, **kw):
    return await capability_canon.canonicalize(pool, _Emb(), name, agent_id="a", **kw)


async def test_off_returns_name_verbatim(monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canonicalize", False)
    assert await _call(_Pool(), "some-cap") == "some-cap"


async def test_empty_name_is_noop():
    assert await _call(_Pool(), "   ") == ""


async def test_tier1_cosine_reuse_above_threshold():
    pool = _Pool([{"canonical": "access-to-docs", "sim": 0.93}])
    assert await _call(pool, "access-to-documentation") == "access-to-docs"
    assert _bumped(pool)


async def test_tier3_register_new_below_floor():
    pool = _Pool([{"canonical": "access-to-docs", "sim": 0.40}])
    assert await _call(pool, "email-account") == "email-account"
    assert _inserted(pool)


async def test_tier3_register_new_when_store_empty():
    pool = _Pool([])
    assert await _call(pool, "first-cap") == "first-cap"
    assert _inserted(pool)


async def test_band_without_llm_registers_new(monkeypatch):
    # sim in the ambiguous band but canon_llm OFF → no LLM, falls through to register new.
    pool = _Pool([{"canonical": "access-to-docs", "sim": 0.75}])
    assert await _call(pool, "documentation-portal-access", backends=["http://x"], model="m") == "documentation-portal-access"
    assert _inserted(pool)


async def test_tier2_llm_match_reuses(monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canon_llm", True)
    async def fake_adj(name, candidates, **k):
        return "access-to-docs"                       # LLM says: same acquisition target
    monkeypatch.setattr(capability_canon, "_adjudicate", fake_adj)
    pool = _Pool([{"canonical": "access-to-docs", "sim": 0.75}])
    assert await _call(pool, "documentation-portal-access", backends=["http://x"], model="m") == "access-to-docs"
    assert _bumped(pool) and not _inserted(pool)


async def test_tier2_llm_says_new_registers(monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canon_llm", True)
    async def fake_adj(name, candidates, **k):
        return None                                   # LLM says: NEW / no match
    monkeypatch.setattr(capability_canon, "_adjudicate", fake_adj)
    pool = _Pool([{"canonical": "access-to-docs", "sim": 0.75}])
    assert await _call(pool, "write-access-to-crm", backends=["http://x"], model="m") == "write-access-to-crm"
    assert _inserted(pool)


async def test_fail_open_on_error():
    class _Boom:
        async def execute(self, *a):
            return None
        async def fetch(self, *a):
            raise RuntimeError("boom")
    assert await _call(_Boom(), "x") == "x"
