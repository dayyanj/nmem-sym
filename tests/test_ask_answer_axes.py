"""T129 tail — the sym ask-answer intake writes the split axes, not the retired
`source_material` grounding. A person's answer is an UNVERIFIED claim: origin='human',
grounding='inferred'. No DB — a fake memory records the journal.add kwargs.
"""
from unittest.mock import MagicMock

import pytest

from nmem_sym.bridge import SymbolBridge


class FakeJournal:
    def __init__(self):
        self.adds = []

    async def add(self, **kw):
        self.adds.append(kw)


class FakeMemory:
    def __init__(self):
        self.journal = FakeJournal()


def _bridge():
    b = SymbolBridge(MagicMock())
    b._memory = FakeMemory()
    b.effective_owner = lambda: "agent:test"
    return b


@pytest.mark.asyncio
async def test_ask_answer_writes_human_inferred():
    b = _bridge()
    await b._ingest_ask_answer("what is X?", "X is Y, per the vendor", "Operator", 7)
    assert len(b._memory.journal.adds) == 1
    kw = b._memory.journal.adds[0]
    assert kw["origin"] == "human"              # a PERSON asserted it
    assert kw["grounding"] == "inferred"        # unverified confidence
    assert kw["grounding"] != "source_material"  # the retired value is gone
    assert kw["record_type"] == "evidence"
    assert "from:Operator" in kw["tags"]


@pytest.mark.asyncio
async def test_ask_answer_noop_on_empty_answer():
    b = _bridge()
    await b._ingest_ask_answer("q?", "   ", "who", None)
    assert b._memory.journal.adds == []


@pytest.mark.asyncio
async def test_ask_answer_noop_without_journal():
    b = SymbolBridge(MagicMock())
    b._memory = object()                          # no `journal` attribute
    b.effective_owner = lambda: "agent:test"
    await b._ingest_ask_answer("q?", "a real answer", "who", 1)   # must not raise
