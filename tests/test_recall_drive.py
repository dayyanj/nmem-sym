"""
Recall drive — nmem-sym's amplification of nmem's autonomous retrieve, and the Phase-1
REFERENCE closed loop (`_design/drives-feed-discharge-map.md` §5). It is the template every
other per-drive session copies:

  • INTAKE   — `seed_recall` mirrors a target-bearing `recall_query` concern (recall's only feed;
               it has no passive drift and no event feed — a query is required to surface FOR).
  • DISCHARGE— `_do_recall` → nmem `request_surface_receipt`; the live ≥1-memory verdict is the
               bridge-projection pattern (Law-6 live-state rule keeps it in the handler, not the
               pure seam), reported as 1.0 (genuine surface) / 0.0 (no_match, no-op).
  • SEAM     — the registry OutcomePredicate `RECALL_SURFACE_PREDICATE` is the pure re-gate:
               full discharge ONLY on a complete surface (reported≥1.0); never partial/proxy.
  • FAILURE  — a no_match is honest-0 + the R4 `drive_backoff` ledger + a pump-gate that suspends
               re-seeding a dead query (never fabricated futility: non-attempts get an admission
               delay only, I5).

Covers: opt-in construction, the action map, seam predicate + authorize_discharge, seed_recall
intake, and _do_recall's contract-path discharge/backoff semantics.
"""
from types import SimpleNamespace

import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym import drive_backoff
from nmem_sym.drives import DriveAccumulator, DRIVE_ACTIONS
from nmem_sym.concerns import concern_key
from nmem_sym.bridge import SymbolBridge

from tests.test_bridge import make_mock_graph


def test_action_map_has_recall():
    assert DRIVE_ACTIONS.get("recall") == "recall"


def test_recall_drive_absent_by_default(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", False)
    acc = DriveAccumulator()
    assert "recall" not in acc.drives


def test_recall_drive_present_when_enabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", True)
    acc = DriveAccumulator()
    assert "recall" in acc.drives
    # conservative: high threshold so it never dominates intrinsic drives
    assert acc.drives["recall"].params.threshold >= 0.85


def _bridge_with_memory(request_surface_ret):
    bridge = SymbolBridge(make_mock_graph())
    mem = AsyncMock()
    mem.request_surface = AsyncMock(return_value=request_surface_ret)
    # hasattr(mem, "request_surface") is True on an AsyncMock, which is what we want
    bridge._memory = mem
    return bridge, mem


@pytest.mark.asyncio
async def test_do_recall_offers_and_returns(monkeypatch):
    # v1.0.0 defaults turn drives_contract_recall on; with an AsyncMock mem (which auto-has
    # request_surface_receipt) that takes the contract path. This test covers the LEGACY bare
    # request_surface path, so force it off.
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", False)
    monkeypatch.setattr(sym_config.settings, "recall_agent_id", "default")
    bridge, mem = _bridge_with_memory(True)
    # should NOT raise when something was surfaced
    await bridge._do_recall({"description": "stripe refund reconciliation"})
    mem.request_surface.assert_awaited_once()
    args, kwargs = mem.request_surface.await_args
    assert args[0] == "stripe refund reconciliation"
    assert args[1] == "default"


@pytest.mark.asyncio
async def test_do_recall_defers_relief_when_nothing_surfaced(monkeypatch):
    # nmem surfaced nothing → benign no-op, NOT a bridge error. _do_recall returns
    # False so the caller reports strength 0.0 (pressure not discharged) without a
    # traceback. A no-match is the normal outcome on a sparse store or specific query.
    # (LEGACY path — v1.0.0 defaults contract-recall on; force off to hit bare request_surface.)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", False)
    bridge, mem = _bridge_with_memory(False)
    assert await bridge._do_recall({"description": "unseen topic"}) is False
    mem.request_surface.assert_awaited_once()


@pytest.mark.asyncio
async def test_do_recall_defers_when_no_memory_attached():
    # no nmem to surface from → benign no-op, returns False (never asks).
    bridge = SymbolBridge(make_mock_graph())
    bridge._memory = None
    assert await bridge._do_recall({"description": "x"}) is False


@pytest.mark.asyncio
async def test_do_recall_defers_when_no_query():
    # target-less recall pressure → nothing to surface for, returns False without asking.
    bridge, mem = _bridge_with_memory(True)
    assert await bridge._do_recall({}) is False
    mem.request_surface.assert_not_awaited()


# ── The registry OutcomePredicate seam (Law 1): recall's pure surface re-gate ──

def test_recall_predicate_is_homed_in_the_registry():
    assert reg.DRIVE_REGISTRY["recall"].outcome_predicates == {
        "recall_query": reg.RECALL_SURFACE_PREDICATE}
    assert reg.DRIVE_REGISTRY["recall"].has_outcome_predicate is True


@pytest.mark.parametrize("reported,authorized", [
    (1.0, 1.0),    # genuine complete surface → discharge
    (0.0, 0.0),    # no_match / no-op → nothing
    (0.6, 0.0),    # PARTIAL → nothing: recall never takes partial/proxy credit (Law 1)
    (0.99, 0.0),   # anything short of a complete surface → nothing
])
def test_recall_predicate_full_discharge_only_on_complete_surface(reported, authorized):
    p = reg.outcome_predicate_for("recall", "recall_query")
    assert p.evaluate(reported=reported) == authorized


def test_authorize_discharge_regates_recall_through_the_seam():
    """dispatch (drives.py tick/discharge) consults authorize_discharge; for a recall_query concern
    it applies the surface predicate. Byte-identical for recall's real reported strengths {0.0, 1.0}."""
    assert reg.authorize_discharge("recall", "recall_query", 1.0) == 1.0   # genuine surface
    assert reg.authorize_discharge("recall", "recall_query", 0.0) == 0.0   # no_match
    assert reg.authorize_discharge("recall", "recall_query", 0.5) == 0.0   # no partial credit
    # a diffuse recall firing (no target_kind) is passed through verbatim
    assert reg.authorize_discharge("recall", None, 1.0) == 1.0


@pytest.mark.asyncio
async def test_recall_predicate_regates_partial_in_real_dispatch(monkeypatch):
    """Teeth in REAL settlement (no drives.py edit): a path reporting a PARTIAL strength for a
    recall_query concern is re-gated to 0.0 by the registered seam predicate, so the concern is NOT
    partially discharged — it keeps its pressure and re-fires (recall is binary: surfaced or not)."""
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", True)
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    acc = DriveAccumulator()
    acc.concerns.reinforce("recall", "recall_query", {"query": "q"}, 1.0, "q", 3.0)
    key = concern_key("recall", "recall_query", {"query": "q"})

    async def partial(_intent):
        return 0.6                       # some path claims partial success …

    acc.on_intent(partial)
    await acc.tick(dt=0.0)

    c = acc.concerns.get(key)
    assert c is not None
    assert c.pressure == pytest.approx(1.0)   # … but the seam vetoed the partial → nothing discharged


# ── INTAKE: seed_recall is recall's only feed (a targeted recall_query concern) ──

def _recall_bridge(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", True)
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    bridge = SymbolBridge(make_mock_graph())
    bridge._drives = DriveAccumulator()
    return bridge


def test_seed_recall_mints_targeted_concern(monkeypatch):
    bridge = _recall_bridge(monkeypatch)
    assert bridge.seed_recall("stripe refund reconciliation") is True
    concerns = [c for c in bridge._drives.concerns.all()
                if c.drive == "recall" and c.target_kind == "recall_query"]
    assert len(concerns) == 1
    assert concerns[0].description == "stripe refund reconciliation"
    # the concern raises recall's actionable pressure to/above threshold — it can now fire
    recall = bridge._drives.drives["recall"]
    assert bridge._drives._total_pressure("recall", recall) >= recall.params.threshold


def test_seed_recall_is_idempotent(monkeypatch):
    """mirror() SETS pressure — re-seeding the same query doesn't stack concerns (no overproduction)."""
    bridge = _recall_bridge(monkeypatch)
    bridge.seed_recall("same query")
    bridge.seed_recall("same query")
    recall_concerns = [c for c in bridge._drives.concerns.all() if c.target_kind == "recall_query"]
    assert len(recall_concerns) == 1


def test_seed_recall_noop_without_query(monkeypatch):
    bridge = _recall_bridge(monkeypatch)
    assert bridge.seed_recall("   ") is False
    assert not [c for c in bridge._drives.concerns.all() if c.target_kind == "recall_query"]


def test_seed_recall_suppressed_under_active_backoff(monkeypatch):
    """§10/R4 PUMP GATE: a query with an active no_match backoff is NOT re-seeded — a dead query
    stops re-firing every pursuit until its retry expires or new memory reopens it."""
    bridge = _recall_bridge(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    q = "dead query"
    bridge._recall_backoff_suspended = {bridge._recall_fingerprint(q): object()}
    assert bridge.seed_recall(q) is False
    assert not [c for c in bridge._drives.concerns.all() if c.target_kind == "recall_query"]


# ── DISCHARGE + FAILURE: _do_recall's §10/R4 contract path (typed receipt → ledger) ──

def _receipt(outcome, *, result_count=0, corpus_revision=0):
    return SimpleNamespace(outcome=outcome, result_count=result_count, corpus_revision=corpus_revision)


def _contract_bridge(monkeypatch, receipt):
    monkeypatch.setattr(sym_config.settings, "drives_contract_recall", True)
    monkeypatch.setattr(sym_config.settings, "recall_agent_id", "michelle")
    bridge = SymbolBridge(make_mock_graph())
    mem = AsyncMock()
    mem.request_surface_receipt = AsyncMock(return_value=receipt)
    bridge._memory = mem
    return bridge


@pytest.mark.asyncio
async def test_do_recall_contract_surface_clears_backoff(monkeypatch):
    """GENUINE DISCHARGE: a ≥1-memory surface returns True (→ handler reports 1.0 → predicate
    authorizes full discharge) and CLEARS the backoff ledger (a real retrieval transition)."""
    bridge = _contract_bridge(monkeypatch, _receipt("surfaced", result_count=3))
    cleared, no_match = AsyncMock(), AsyncMock()
    monkeypatch.setattr(drive_backoff, "clear", cleared)
    monkeypatch.setattr(drive_backoff, "record_no_match", no_match)
    assert await bridge._do_recall({"description": "known topic"}) is True
    cleared.assert_awaited_once()
    no_match.assert_not_awaited()


@pytest.mark.asyncio
async def test_do_recall_contract_no_match_records_backoff_and_defers(monkeypatch):
    """HONEST-0 + BACKOFF: a real no_match (searched, nothing) returns False (→ handler reports 0.0,
    pressure persists) and accrues the R4 futility ledger."""
    bridge = _contract_bridge(monkeypatch, _receipt("no_match"))
    rec = AsyncMock(return_value={"next_retry_at": None})
    monkeypatch.setattr(drive_backoff, "record_no_match", rec)
    assert await bridge._do_recall({"description": "unseen topic"}) is False
    rec.assert_awaited_once()


@pytest.mark.asyncio
async def test_do_recall_hollow_surface_is_no_match(monkeypatch):
    """HOLLOW SURFACE: a 'surfaced' receipt with 0 MEMORY results (only incidental skill matches) is
    futility FOR RECALL → treated as no_match: records backoff, returns False, never clears — so a
    0-memory surface can't falsely discharge (this was the observed churn)."""
    bridge = _contract_bridge(monkeypatch, _receipt("surfaced", result_count=0))
    rec, clr = AsyncMock(return_value={"next_retry_at": None}), AsyncMock()
    monkeypatch.setattr(drive_backoff, "record_no_match", rec)
    monkeypatch.setattr(drive_backoff, "clear", clr)
    assert await bridge._do_recall({"description": "hollow"}) is False
    rec.assert_awaited_once()
    clr.assert_not_awaited()


@pytest.mark.asyncio
async def test_do_recall_non_attempt_never_accrues_futility(monkeypatch):
    """I5: an 'unavailable' (a NON-attempt — we never actually searched) records an admission delay
    only, NEVER a no_match futility increment. Returns False (deferred); the need is not futile."""
    bridge = _contract_bridge(monkeypatch, _receipt("unavailable"))
    rec, non = AsyncMock(), AsyncMock()
    monkeypatch.setattr(drive_backoff, "record_no_match", rec)
    monkeypatch.setattr(drive_backoff, "record_non_attempt", non)
    assert await bridge._do_recall({"description": "infra down"}) is False
    rec.assert_not_awaited()
    non.assert_awaited_once()
