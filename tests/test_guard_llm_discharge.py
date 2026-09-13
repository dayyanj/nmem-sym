"""Phase-0 CI guard — Law 6: an LLM call's completion may never, by itself, authorize discharge.

`_design/drives-feed-discharge-map.md` §6 Law 6: LLM generation is a *feed*; discharge must be
re-earned by a deterministic predicate over the committed state. This guard is **behavioural**
(codex): it EXERCISES the real bridge handlers via `_handle_drive_intent` and asserts the actual
`outcome_strength`, rather than trusting the registry's `llm_feed_action` metadata.

Properties:
  1. Honest-no-op actions return **0.0** when they did no real work (no phantom discharge).
  2. Diffuse `verify` under the relief engine, with low-confidence hypotheses present, returns
     **0.0** *and does not escalate to the generative dreamstate* (spied) — LLM generation is not
     a discharge.
  3. Legacy `extract` (non-contract competence) exercises the generation seam yet full-discharges
     with no committed-improvement predicate = the §5 Law-6 VIOLATION → `xfail(strict, raises=
     AssertionError)`, which the Competence Phase-1 session turns green (then this xfail is
     removed). Scoping `raises=AssertionError` means an *unrelated* crash surfaces as a real error
     (never silently masked); requiring `== 0.0` means a *partial* phantom (e.g. 0.5) also fails.
"""
from unittest.mock import AsyncMock

import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.drives import Intent
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


def _intent(action, drive="competence"):
    return Intent(drive_name=drive, action=action, pressure=1.0)


@pytest.fixture
def honest_bridge(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    return SymbolBridge(make_mock_graph())


# ── 1. Honest no-op: actions that did nothing must discharge 0.0 ─────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("action,drive", [
    ("defer", "coherence"),
    ("recall", "recall"),                 # no memory connected → benign no-op
    ("ground_sensory", "integration"),    # stub, host-actuated
    ("communicate", "communication"),     # stub, host-actuated
])
async def test_noop_actions_discharge_zero(honest_bridge, action, drive):
    result = await honest_bridge._handle_drive_intent(_intent(action, drive))
    assert result == 0.0, f"{action} on a no-op must not phantom-discharge"


@pytest.mark.asyncio
async def test_reconcile_diffuse_empty_discharges_zero(honest_bridge):
    """Diffuse reconcile with no contradiction in the (empty mock) graph → 0.0, generating
    nothing (Law-6 clean: reconcile never touches the LLM)."""
    honest_bridge._graph.pool.fetch = AsyncMock(return_value=[])
    honest_bridge._graph.pool.fetchval = AsyncMock(return_value=None)
    result = await honest_bridge._handle_drive_intent(_intent("reconcile", "coherence"))
    assert result == 0.0


# ── 2. Diffuse verify does NOT escalate to generative dreamstate under the engine ─

@pytest.mark.asyncio
async def test_verify_reports_zero_without_escalating_to_dreamstate(honest_bridge, monkeypatch):
    """With the relief engine on and low-confidence hypotheses present, a diffuse verify reports
    an honest 0.0 AND does NOT run the generative dreamstate (spied) — LLM generation is not a
    discharge (Law 6). The deterministic grounding path is what discharges elsewhere."""
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    honest_bridge._graph.pool.fetchval = AsyncMock(return_value=5)   # 5 low-confidence hypotheses
    dreamstate_spy = AsyncMock()
    monkeypatch.setattr(honest_bridge, "_do_dreamstate", dreamstate_spy)
    result = await honest_bridge._handle_drive_intent(_intent("verify", "uncertainty"))
    assert result == 0.0
    dreamstate_spy.assert_not_awaited()      # no generative escalation


# ── 3. The known Law-6 violation: legacy generic extract full-discharges ─────

@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Competence Phase-1: split `extract` into an LLM feed + a deterministic "
                   "capability-improvement predicate (Law 6). Until then generic extract "
                   "full-discharges competence on generation alone. Remove this xfail when the "
                   "split lands (it will XPASS and this strict marker will fail).")
async def test_extract_must_not_full_discharge_on_generation(honest_bridge):
    result = await honest_bridge._handle_drive_intent(_intent("extract", "competence"))
    honest_bridge._graph.extract.assert_awaited()   # the generation seam WAS exercised …
    assert result == 0.0                             # … yet with no committed-improvement predicate
                                                     # it must discharge 0.0 (0.5 also fails: no
                                                     # partial phantom allowed)


# ── Metadata self-consistency: the declared violation set is EXACT (codex) ────

KNOWN_LLM_FEED_VIOLATIONS = {"competence"}   # extract, split by the Competence Phase-1 session


def test_llm_feed_violation_set_is_exactly_the_known_set():
    """A drive whose action reaches the LLM seam with no deterministic predicate is a Law-6
    violation. The computed set must EQUAL the tracked allowlist — so a newly-declared violation
    fails (not silently allowed) AND a stale exemption fails once its drive is fixed (codex). The
    behavioural extract xfail above is the independent teeth."""
    computed = {name for name, spec in reg.DRIVE_REGISTRY.items()
                if spec.llm_feed_action and not spec.has_outcome_predicate}
    assert computed == KNOWN_LLM_FEED_VIOLATIONS
