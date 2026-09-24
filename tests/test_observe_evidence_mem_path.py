"""T057 — observe_hypothesis_evidence's mem-path must call mem.ltm.save with agent_id AND metadata.

The call previously omitted agent_id (required by core LTMTier.save) and passed metadata= (which core
didn't accept) → TypeError → the mem-path threw, so evidence never went through save() and never fired
`ltm.saved` (→ no graph extraction). DB-free: a fake mem captures the save kwargs.
"""
from types import SimpleNamespace

import pytest

from nmem_sym.api import SymbolGraph


class _LTM:
    def __init__(self):
        self.calls = []

    async def save(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(id=123)


@pytest.mark.asyncio
async def test_mem_path_passes_agent_id_and_metadata():
    g = SymbolGraph.__new__(SymbolGraph)          # bypass __init__; the mem-path uses only mem + params
    ltm = _LTM()
    rid = await g.observe_hypothesis_evidence(5, "X reduces Y", mem=SimpleNamespace(ltm=ltm), supports=True)
    assert rid == 123                              # returned the saved id (no TypeError)
    assert len(ltm.calls) == 1
    kw = ltm.calls[0]
    assert "agent_id" in kw                        # REQUIRED by core save (was missing → TypeError)
    assert kw["metadata"] == {"hypothesis_id": 5, "supports": True}
    assert kw["category"] == "hypothesis_evidence"
    assert kw["record_type"] == "evidence"         # matches the raw fallback's record_type
    assert kw["key"] == "hypothesis_5_evidence"


@pytest.mark.asyncio
async def test_supports_false_recorded_in_metadata():
    g = SymbolGraph.__new__(SymbolGraph)
    ltm = _LTM()
    await g.observe_hypothesis_evidence(9, "X does NOT reduce Y",
                                        mem=SimpleNamespace(ltm=ltm), supports=False)
    assert ltm.calls[0]["metadata"] == {"hypothesis_id": 9, "supports": False}
