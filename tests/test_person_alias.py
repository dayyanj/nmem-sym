"""Person-alias layer (Phase 6-A dossier convergence) — the additive, reversible record that two
ids name one person, over a fake pool. record → aliases_of (symmetric, one-hop) → delete cascade,
plus the no-op / fail-open guards.
"""
import pytest

from nmem_sym import person_alias as pa


class _AliasPool:
    """In-memory fake honouring the alias table's insert / dedup / select / delete semantics."""
    def __init__(self):
        self.rows: list[dict] = []      # {owner_agent, ref_a, ref_b, source}

    async def execute(self, sql, *a):
        if "INSERT INTO symbol_person_aliases" in sql:
            owner, ra, rb, src = a
            for r in self.rows:
                if (r["owner_agent"], r["ref_a"], r["ref_b"]) == (owner, ra, rb):
                    if src:
                        r["source"] = src               # ON CONFLICT refresh
                    return
            self.rows.append({"owner_agent": owner, "ref_a": ra, "ref_b": rb, "source": src})
        # CREATE TABLE / INDEX DDL: no-op

    async def fetch(self, sql, *a):
        if "DELETE FROM symbol_person_aliases" in sql:
            owner, wanted = a[0], set(a[1])
            kept, gone = [], []
            for r in self.rows:
                if r["owner_agent"] == owner and (r["ref_a"] in wanted or r["ref_b"] in wanted):
                    gone.append(r)
                else:
                    kept.append(r)
            self.rows = kept
            return [{"id": i} for i, _ in enumerate(gone)]
        # SELECT ref_a, ref_b WHERE owner AND (ref_a=$2 OR ref_b=$2)
        owner, ref = a[0], a[1]
        return [r for r in self.rows
                if r["owner_agent"] == owner and (r["ref_a"] == ref or r["ref_b"] == ref)]


@pytest.fixture
def _ready(monkeypatch):
    monkeypatch.setattr(pa, "_table_ready", True)


@pytest.mark.asyncio
async def test_record_and_read_symmetric(_ready):
    p = _AliasPool()
    assert await pa.record_alias(p, owner_agent="m", ref_a="person:7", ref_b="Operator") is True
    # symmetric: queried from either side returns the other, regardless of insertion order
    assert await pa.aliases_of(p, owner_agent="m", ref="person:7") == {"Operator"}
    assert await pa.aliases_of(p, owner_agent="m", ref="Operator") == {"person:7"}
    # recording the reverse pair is the SAME row (canonical order) — no duplicate
    assert await pa.record_alias(p, owner_agent="m", ref_a="Operator", ref_b="person:7") is True
    assert len(p.rows) == 1


@pytest.mark.asyncio
async def test_record_noop_on_empty_or_self(_ready):
    p = _AliasPool()
    assert await pa.record_alias(p, owner_agent="m", ref_a="x", ref_b="x") is False   # self
    assert await pa.record_alias(p, owner_agent="m", ref_a="", ref_b="y") is False    # empty
    assert await pa.record_alias(p, owner_agent="m", ref_a="a", ref_b="  ") is False  # blank
    assert p.rows == []


@pytest.mark.asyncio
async def test_aliases_of_is_per_owner(_ready):
    p = _AliasPool()
    await pa.record_alias(p, owner_agent="alice", ref_a="person:7", ref_b="Operator")
    assert await pa.aliases_of(p, owner_agent="bob", ref="person:7") == set()   # not bob's view


@pytest.mark.asyncio
async def test_aliases_of_multiple_and_excludes_self(_ready):
    p = _AliasPool()
    await pa.record_alias(p, owner_agent="m", ref_a="person:7", ref_b="Operator")
    await pa.record_alias(p, owner_agent="m", ref_a="person:7", ref_b="dj@host")
    aset = await pa.aliases_of(p, owner_agent="m", ref="person:7")
    assert aset == {"Operator", "dj@host"} and "person:7" not in aset


@pytest.mark.asyncio
async def test_delete_cascade_removes_touching_rows(_ready):
    p = _AliasPool()
    await pa.record_alias(p, owner_agent="m", ref_a="person:7", ref_b="Operator")
    await pa.record_alias(p, owner_agent="m", ref_a="person:7", ref_b="dj@host")
    await pa.record_alias(p, owner_agent="m", ref_a="person:9", ref_b="Someone")
    n = await pa.delete_aliases_for(p, owner_agent="m", refs=["person:7"])
    assert n == 2
    assert await pa.aliases_of(p, owner_agent="m", ref="person:7") == set()
    assert await pa.aliases_of(p, owner_agent="m", ref="person:9") == {"Someone"}   # untouched


@pytest.mark.asyncio
async def test_reads_fail_open(_ready):
    class _Boom:
        async def execute(self, *a): raise RuntimeError("db down")
        async def fetch(self, *a): raise RuntimeError("db down")
    assert await pa.aliases_of(_Boom(), owner_agent="m", ref="x") == set()
    assert await pa.delete_aliases_for(_Boom(), owner_agent="m", refs=["x"]) == 0
    # a write hiccup returns False, never raises
    assert await pa.record_alias(_Boom(), owner_agent="m", ref_a="a", ref_b="b") is False
