"""Conditional self-model (Slice D+) — self_capability_stats + metacognitive stance.

Pure dataclass tests (the known/strong/weak/unfamiliar logic) + mock-pool tests.
Opt-in; default off is a no-op.
"""
import pytest

from nmem_sym import config as ccfg
from nmem_sym import capability
from nmem_sym.capability import (
    CapabilityStat,
    assess_capability,
    format_capability_context,
    record_capability_outcome,
)


class _Pool:
    def __init__(self, rows=None, row=None, raise_on=None):
        self._rows = rows or []
        self._row = row
        self._raise_on = raise_on
        self.execs = []

    async def execute(self, sql, *args):
        if self._raise_on == "execute":
            raise RuntimeError("execute boom")
        self.execs.append((sql, args))

    async def fetchrow(self, sql, *args):
        if self._raise_on == "fetchrow":
            raise RuntimeError("fetchrow boom")
        return self._row

    async def fetch(self, sql, *args):
        return self._rows


def _row(capability="code_fix", succ=9, fail=1, samples=10, mts=0.8):
    return {"agent_id": "", "capability": capability, "success_count": succ,
            "failure_count": fail, "sample_size": samples, "mean_task_success": mts,
            "best_strategy": "", "failure_modes": ""}


@pytest.fixture(autouse=True)
def _reset_table(monkeypatch):
    monkeypatch.setattr(capability, "_table_ready", False)
    monkeypatch.setattr(capability, "_scoped_table_ready", False)


# ── CapabilityStat derived assessment (pure) ─────────────────────

def _stat(succ, fail, samples=None, mts=0.0):
    return CapabilityStat("cap", succ, fail,
                          samples if samples is not None else succ + fail, mts)


def test_stance_unfamiliar_below_min_samples():
    s = _stat(2, 1)                                   # 3 samples < KNOWN_MIN_SAMPLES(5)
    assert s.known is False and s.stance == "unfamiliar"


def test_stance_strong_weak_mixed():
    assert _stat(9, 1).stance == "strong"            # 0.90 ≥ 0.7
    assert _stat(2, 8).stance == "weak"              # 0.20 ≤ 0.4
    assert _stat(5, 5).stance == "mixed"             # 0.50 between
    assert _stat(9, 1).success_rate == pytest.approx(0.9)


def test_confidence_saturates_at_confident_n():
    assert _stat(20, 0).confidence == pytest.approx(1.0)
    assert _stat(10, 0).confidence == pytest.approx(0.5)   # 10 / CONFIDENT_N(20)


# ── record_capability_outcome ────────────────────────────────────

@pytest.mark.asyncio
async def test_record_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", False)
    pool = _Pool()
    assert await record_capability_outcome(pool, capability="code_fix", success=True) is False
    assert pool.execs == []


@pytest.mark.asyncio
async def test_record_empty_capability_is_noop(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True)
    assert await record_capability_outcome(_Pool(), capability="", success=True) is False


@pytest.mark.asyncio
async def test_record_success_and_failure_args(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True)
    pool = _Pool()
    await record_capability_outcome(pool, capability="code_fix", success=True)
    up = next(c for c in pool.execs if "INSERT INTO self_capability_stats" in c[0])
    assert up[1] == ("", "code_fix", 1, 0, 1.0)      # agent, cap, succ, fail, task_success
    pool2 = _Pool()
    await record_capability_outcome(pool2, capability="code_fix", success=False)
    up2 = next(c for c in pool2.execs if "INSERT INTO self_capability_stats" in c[0])
    assert up2[1] == ("", "code_fix", 0, 1, 0.0)


@pytest.mark.asyncio
async def test_record_failure_forces_zero_task_success(monkeypatch):
    """Codex P2: a failed attempt with a positive diagnostic utility must NOT raise
    mean_task_success — force it to 0.0 (mirrors episodes' A2 rule)."""
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True)
    pool = _Pool()
    await record_capability_outcome(pool, capability="code_fix", success=False,
                                    task_success=0.9)      # caller-reported diagnostic value
    up = next(c for c in pool.execs if "INSERT INTO self_capability_stats" in c[0])
    assert up[1] == ("", "code_fix", 0, 1, 0.0)            # clamped to 0.0, not 0.9


@pytest.mark.asyncio
async def test_record_fail_open(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True)
    assert await record_capability_outcome(_Pool(raise_on="execute"),
                                           capability="x", success=True) is False


# ── assess_capability / format_capability_context ────────────────

@pytest.mark.asyncio
async def test_assess_hit_miss_disabled(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True)
    s = await assess_capability(_Pool(row=_row(succ=9, fail=1, samples=10)), "code_fix")
    assert s is not None and s.stance == "strong"
    assert await assess_capability(_Pool(row=None), "unknown") is None
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", False)
    assert await assess_capability(_Pool(row=_row()), "code_fix") is None


@pytest.mark.asyncio
async def test_format_context_groups_by_stance(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", True)
    rows = [
        _row("code_investigate", succ=18, fail=2, samples=20, mts=0.9),   # strong
        _row("code_fix", succ=3, fail=12, samples=15, mts=0.2),           # weak
        _row("computer_use", succ=1, fail=1, samples=2, mts=0.5),         # unfamiliar
    ]
    out = await format_capability_context(_Pool(rows=rows))
    assert "strong at code_investigate" in out
    assert "weak at code_fix" in out and "change approach" in out
    assert "unfamiliar with computer_use" in out and "test rather than assume" in out


# ── scoped competence (metacog step 1.5) ─────────────────────────

from nmem_sym.capability import (              # noqa: E402
    record_scoped_capability_outcome,
    assess_scoped_capability,
)


def _scoped_row(venture="spwig", domain="architecture", capability="",
                succ=8, fail=2, samples=10, mts=0.8):
    return {"venture": venture, "domain": domain, "capability": capability,
            "success_count": succ, "failure_count": fail, "sample_size": samples,
            "mean_task_success": mts}


@pytest.mark.asyncio
async def test_scoped_record_disabled_is_noop(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", False, raising=False)
    pool = _Pool()
    assert await record_scoped_capability_outcome(
        pool, venture="spwig", domain="arch", success=True) is False
    assert pool.execs == []


@pytest.mark.asyncio
async def test_scoped_record_requires_venture_and_domain(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    assert await record_scoped_capability_outcome(
        _Pool(), venture="", domain="arch", success=True) is False
    assert await record_scoped_capability_outcome(
        _Pool(), venture="spwig", domain="", success=True) is False


@pytest.mark.asyncio
async def test_scoped_record_args(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    pool = _Pool()
    await record_scoped_capability_outcome(
        pool, venture="spwig", domain="architecture", capability="code_fix",
        success=True, agent_id="a1")
    up = next(c for c in pool.execs if "INSERT INTO self_capability_scoped" in c[0])
    # agent, venture, domain, capability, succ, fail, task_success
    assert up[1] == ("a1", "spwig", "architecture", "code_fix", 1, 0, 1.0)


@pytest.mark.asyncio
async def test_scoped_record_failure_forces_zero_task_success(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    pool = _Pool()
    await record_scoped_capability_outcome(
        pool, venture="spwig", domain="arch", success=False, task_success=0.9)
    up = next(c for c in pool.execs if "INSERT INTO self_capability_scoped" in c[0])
    assert up[1][4:] == (0, 1, 0.0)                # succ, fail, task_success clamped


@pytest.mark.asyncio
async def test_assess_scoped_hit_miss_disabled(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    s = await assess_scoped_capability(
        _Pool(row=_scoped_row()), venture="spwig", domain="architecture")
    assert s is not None and s.stance == "strong"
    assert s.venture == "spwig" and s.domain == "architecture"
    # missing scope → None
    assert await assess_scoped_capability(_Pool(row=_scoped_row()), venture="", domain="d") is None
    # disabled → None
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", False, raising=False)
    assert await assess_scoped_capability(
        _Pool(row=_scoped_row()), venture="spwig", domain="architecture") is None


@pytest.mark.asyncio
async def test_scoped_record_fail_open(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "metacog_scoped_competence_enabled", True, raising=False)
    assert await record_scoped_capability_outcome(
        _Pool(raise_on="execute"), venture="v", domain="d", success=True) is False


@pytest.mark.asyncio
async def test_format_context_empty_when_disabled(monkeypatch):
    monkeypatch.setattr(ccfg.settings, "self_capability_enabled", False)
    assert await format_capability_context(_Pool(rows=[_row()])) == ""
