"""nmem-sym must write into nmem's memory as THE AGENT, not as a generic "nmem-sym".

nmem-sym is one agent's inference layer, not a second correspondent. Writing under a literal made
every journal entry / curiosity signal / LTM row it produced look like a separate party, which
breaks two things concretely:

  * `nmem.conflicts` detects contradictions ACROSS agents — an agent disagreeing with its own
    symbolic layer registered as two parties in dispute.
  * `nmem_agent_trust` is keyed by agent_id — on a hive, EVERY agent's symbolic layer would share
    one trust record, so one agent's bad inferences would move another's reputation.

Observed on the michelle deployment before the fix: 560 journal + 72 curiosity + 33 LTM rows
attributed to "nmem-sym" against ~239 under "michelle", and `entity_reference` present under BOTH
keys — the same record type with two attributions depending on the code path.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym.api import memory_agent_id


def test_resolves_to_the_agent_when_one_is_configured(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "recall_agent_id", "michelle")
    assert memory_agent_id() == "michelle"


def test_falls_back_to_the_literal_only_for_an_anonymous_agent(monkeypatch):
    """An empty agent_id would be worse than a generic one — it would attribute the write to
    nobody. The old literal survives exactly here and nowhere else."""
    monkeypatch.setattr(sym_config.settings, "recall_agent_id", "")
    assert memory_agent_id() == "nmem-sym"


def test_no_hardcoded_identity_remains_at_a_memory_write_site():
    """A regression guard with teeth: the bug was four call sites passing a literal where an owner
    belonged. If someone adds a fifth, this fails."""
    import pathlib
    import re
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "nmem_sym"
    offenders = []
    for path in src.rglob("*.py"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r'(agent_id|source_agent)\s*=\s*"nmem-sym"', line):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, (
        "a memory write is hardcoding the agent identity; use effective_owner() (bridge) or "
        "api.memory_agent_id() so the write is attributed to the agent:\n  "
        + "\n  ".join(offenders))


@pytest.mark.parametrize("owner,expected", [("michelle", "michelle"), ("", "nmem-sym")])
def test_bridge_write_and_readback_resolve_identically(monkeypatch, owner, expected):
    """The journal dual-write and the tier readback MUST agree. A readback under a different key is
    precisely the write≠read split `effective_owner()` was introduced to remove — it would silently
    read back nothing and re-mark entries forever."""
    from nmem_sym.bridge import SymbolBridge
    from tests.test_bridge import make_mock_graph
    b = SymbolBridge(make_mock_graph())
    monkeypatch.setattr(sym_config.settings, "recall_agent_id", owner)
    monkeypatch.setattr(b, "_agent_id", "")
    assert (b.effective_owner() or "nmem-sym") == expected
