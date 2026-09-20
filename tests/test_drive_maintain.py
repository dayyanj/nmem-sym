"""A8 maintain — the actuator-availability loop, end to end.

Mirrors ``test_competence_contract_e2e``: the whole loop runs for real (projection → concern mint →
arbiter → ``select_relief_action`` routing → ``_handle_drive_intent`` dispatch →
``_do_restore_capability``); only the external I/O edges are mocked (the ``capability_registry``
read and the remedy arm).

The loop: a registered actuator whose ``availability`` is not 'available' is a MEASURABLE loss of
the agent's own option set — charter #2 MAINTAIN, and the homeostatic half of #7 PRESERVE AGENCY
(drives design §7.4). It mints standing pressure, routes to the remedy arm for an owned workaround,
and discharges ONLY when the projection verifies availability came back.
"""
import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym import remedy
from nmem_sym.bridge import SymbolBridge
from nmem_sym.concerns import concern_key
from nmem_sym.drives import DriveAccumulator
from nmem_sym.relief import select_relief_action
from tests.test_bridge import make_mock_graph

pytestmark = pytest.mark.asyncio


def _c(b, actuator):
    return b._drives.concerns.get(
        concern_key("maintain", "actuator_availability", {"actuator": actuator}))


def _set_registry(b, actuators: dict):
    """Point the projection's capability_registry read at `actuators` (name -> availability)."""
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"name": n, "availability": a} for n, a in sorted(actuators.items())])


@pytest.fixture
def mb(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "maintain_drive_enabled", True)
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "goal_registry_enabled", True)
    b = SymbolBridge(make_mock_graph())
    b._drives = DriveAccumulator()
    b._drives.on_intent(b._handle_drive_intent)
    return b


# ── Declaration ──────────────────────────────────────────────────────────────

def test_spec_is_appended_last_so_arbitration_order_is_unchanged():
    """Registry insertion order is the arbiter's final stable-sort tiebreak. maintain must be
    APPENDED — inserting it would shift every later drive's relative order, which is a behaviour
    change, not a cosmetic one."""
    assert list(reg.DRIVE_REGISTRY)[-1] == "maintain"


def test_flag_off_means_the_drive_is_never_constructed(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "maintain_drive_enabled", False)
    assert "maintain" not in DriveAccumulator().drives


def test_availability_predicate_is_feed_only():
    """Law 6: `restore_capability` reaches the remedy/LLM seam, so it FEEDS. Only the projection's
    verified restoration may discharge — the pure seam clamps any action-reported strength to 0."""
    assert reg.authorize_discharge("maintain", "actuator_availability", 1.0) == 0.0


# ── Intake ───────────────────────────────────────────────────────────────────

async def test_projection_mints_a_standing_concern_per_unavailable_actuator(mb):
    _set_registry(mb, {"calendar": "unavailable", "email": "available", "sms": "degraded"})
    await mb._refresh_maintain_projection()
    for name in ("calendar", "sms"):
        c = _c(mb, name)
        assert c is not None and c.is_contract and c.resolve_on_action is False, name
    assert _c(mb, "email") is None, "an available actuator must not mint pressure"


async def test_projection_is_idempotent(mb):
    _set_registry(mb, {"calendar": "unavailable"})
    await mb._refresh_maintain_projection()
    await mb._refresh_maintain_projection()
    assert len([c for c in mb._drives.concerns.all()
                if c.target_kind == "actuator_availability"]) == 1


async def test_mint_is_bounded_so_a_mass_outage_cannot_flood_the_store(mb, monkeypatch):
    """A deploy or an expired credential can take out every actuator at once. That must raise ONE
    clear pressure, not evict other drives' work past concern_max_per_drive."""
    monkeypatch.setattr(sym_config.settings, "maintain_max_concerns", 3)
    _set_registry(mb, {f"act{i}": "unavailable" for i in range(20)})
    await mb._refresh_maintain_projection()
    minted = [c for c in mb._drives.concerns.all() if c.target_kind == "actuator_availability"]
    assert len(minted) == 3


async def test_missing_registry_table_is_dormant_not_an_error(mb):
    """capability_registry is created lazily by register_actuators, so on a fresh DB it may not
    exist. That is 'no registered actuators', not a fault to log every tick."""
    err = Exception("relation does not exist")
    err.sqlstate = "42P01"
    mb._graph.pool.fetch = AsyncMock(side_effect=err)
    await mb._refresh_maintain_projection()        # must not raise
    assert not [c for c in mb._drives.concerns.all() if c.target_kind == "actuator_availability"]


async def test_a_real_db_error_still_propagates(mb):
    """Only undefined_table is swallowed — a genuine failure must not masquerade as 'dormant'."""
    err = Exception("connection reset")
    err.sqlstate = "08006"
    mb._graph.pool.fetch = AsyncMock(side_effect=err)
    with pytest.raises(Exception):
        await mb._refresh_maintain_projection()


# ── Routing + action ─────────────────────────────────────────────────────────

def test_routing_goes_to_restore_capability_not_improve_capability():
    """The two drives share the remedy ARM but must not share the ACTION — see
    test_handler_records_under_maintain_not_competence for why that matters."""
    class _C:
        drive, target_kind, is_contract = "maintain", "actuator_availability", True
        needs_outward = False
    assert select_relief_action("maintain", _C()).action == "restore_capability"


async def test_fired_intent_reaches_the_remedy_arm_with_the_actuator_name(mb, monkeypatch):
    calls = []

    async def fake_remedy(pool, embedder, *, backends, model, agent_id, capability,
                          reason="competence", benefit_floor=0.0, timeout_s=8.0):
        calls.append({"capability": capability, "reason": reason, "benefit_floor": benefit_floor})
        return f"workaround:{capability}-alt"
    monkeypatch.setattr(remedy, "apply_capability_remedy", fake_remedy)

    _set_registry(mb, {"calendar": "unavailable"})
    await mb._refresh_maintain_projection()
    mb._drives.drives["maintain"].last_triggered = 0.0
    await mb._drives.tick(1.0)

    assert calls, "maintain never reached the remedy arm"
    assert calls[0]["capability"] == "calendar"
    assert calls[0]["reason"] == "maintain", "remedy must be able to tell the two drives apart"
    assert calls[0]["benefit_floor"] > 0


async def test_handler_records_under_maintain_not_competence(mb, monkeypatch):
    """THE anti-collision property. `_do_improve_capability` hardcodes _record_discharge
    ('competence', ...); reusing it would credit maintain's churn to competence's success EWMA,
    silently corrupting the maturity signal of a drive that did nothing."""
    async def terminal_remedy(pool, embedder, *, backends, model, agent_id, capability,
                              reason="competence", benefit_floor=0.0, timeout_s=8.0):
        return f"not_worth_it:{capability}"
    monkeypatch.setattr(remedy, "apply_capability_remedy", terminal_remedy)
    recorded = []
    monkeypatch.setattr(mb._drives, "_record_discharge",
                        lambda name, strength: recorded.append((name, strength)))

    _set_registry(mb, {"calendar": "unavailable"})
    await mb._refresh_maintain_projection()
    mb._drives.drives["maintain"].last_triggered = 0.0
    await mb._drives.tick(1.0)

    assert ("maintain", 0.0) in recorded
    assert not any(n == "competence" for n, _ in recorded), "maintain's churn leaked to competence"


# ── Discharge ────────────────────────────────────────────────────────────────

async def test_verified_restoration_discharges_and_credits_maintain(mb, monkeypatch):
    recorded = []
    monkeypatch.setattr(mb._drives, "_record_discharge",
                        lambda name, strength: recorded.append((name, strength)))
    _set_registry(mb, {"calendar": "unavailable"})
    await mb._refresh_maintain_projection()
    assert _c(mb, "calendar") is not None

    _set_registry(mb, {"calendar": "available"})          # the host brought it back
    await mb._refresh_maintain_projection()
    assert _c(mb, "calendar") is None, "verified restoration did not discharge the concern"
    assert ("maintain", 1.0) in recorded, (
        "the feed-only predicate forces the tick outcome to 0, so the projection MUST credit the "
        "genuine discharge or maturity classifies maintain as pure churn")


async def test_an_actuator_that_merely_disappears_is_not_discharged(mb):
    """Law 1: absence of evidence is not evidence of restoration. A de-registered actuator has not
    come back — claiming the discharge would be a phantom credit."""
    _set_registry(mb, {"calendar": "unavailable"})
    await mb._refresh_maintain_projection()
    _set_registry(mb, {})                                  # vanished from the registry entirely
    await mb._refresh_maintain_projection()
    assert _c(mb, "calendar") is not None, "a vanished actuator was falsely credited as restored"


async def test_action_alone_never_discharges(mb, monkeypatch):
    """Deferred-outward: remedy emitting a workaround is not the actuator coming back."""
    async def fake_remedy(pool, embedder, *, backends, model, agent_id, capability,
                          reason="competence", benefit_floor=0.0, timeout_s=8.0):
        return f"workaround:{capability}-alt"
    monkeypatch.setattr(remedy, "apply_capability_remedy", fake_remedy)
    _set_registry(mb, {"calendar": "unavailable"})
    await mb._refresh_maintain_projection()
    mb._drives.drives["maintain"].last_triggered = 0.0
    await mb._drives.tick(1.0)
    assert _c(mb, "calendar") is not None, "the action discharged a concern it did not resolve"
