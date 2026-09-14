"""Phase C.3 — canonical capability-need identity (capability_canon.canonicalize).

Mock-pool tests of the DECISION logic (reuse >= threshold vs register new vs flag-off vs
fail-open). The pgvector cosine itself is exercised live (michelle real embedder); here the
nearest-match row is canned.
"""
import pytest

from nmem_sym import capability_canon
from nmem_sym import config as scfg

pytestmark = pytest.mark.asyncio


class _Emb:
    def embed(self, t):
        return [0.1] * 384


class _Pool:
    def __init__(self, nearest=None):
        self._nearest = nearest      # {"canonical":..., "sim":...} or None
        self.execs = []

    async def execute(self, sql, *a):
        self.execs.append((sql, a))

    async def fetchrow(self, sql, *a):
        return self._nearest if "SELECT canonical" in sql else None


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(capability_canon, "_table_ready", False)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canonicalize", True)
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canon_threshold", 0.85)


async def test_off_returns_name_verbatim(monkeypatch):
    monkeypatch.setattr(scfg.settings, "capability_acquisition_canonicalize", False)
    assert await capability_canon.canonicalize(_Pool(), _Emb(), "some-cap", agent_id="a") == "some-cap"


async def test_empty_name_is_noop():
    assert await capability_canon.canonicalize(_Pool(), _Emb(), "   ", agent_id="a") == ""


async def test_reuses_similar_above_threshold():
    pool = _Pool(nearest={"canonical": "access-to-docs", "sim": 0.93})
    out = await capability_canon.canonicalize(pool, _Emb(), "access-to-documentation", agent_id="a")
    assert out == "access-to-docs"                                   # collapsed to existing canonical
    assert any("UPDATE symbol_capability_canon" in s and "seen_count" in s for s, _ in pool.execs)


async def test_registers_new_below_threshold():
    pool = _Pool(nearest={"canonical": "access-to-docs", "sim": 0.40})
    out = await capability_canon.canonicalize(pool, _Emb(), "email-account", agent_id="a")
    assert out == "email-account"                                    # too far → kept as new
    assert any("INSERT INTO symbol_capability_canon" in s for s, _ in pool.execs)


async def test_registers_new_when_store_empty():
    pool = _Pool(nearest=None)
    out = await capability_canon.canonicalize(pool, _Emb(), "first-cap", agent_id="a")
    assert out == "first-cap"
    assert any("INSERT INTO symbol_capability_canon" in s for s, _ in pool.execs)


async def test_fail_open_on_error():
    class _Boom:
        async def execute(self, *a):
            return None
        async def fetchrow(self, *a):
            raise RuntimeError("boom")
    assert await capability_canon.canonicalize(_Boom(), _Emb(), "x", agent_id="a") == "x"
