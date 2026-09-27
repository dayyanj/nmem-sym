"""§6.4 competence contract — END-TO-END proof (the graduation harness).

Chains the WHOLE contract lifecycle through the REAL refactored drive_registry + winner-take-all
arbiter + relief routing + intent dispatch, mocking ONLY the external I/O edges (the
``self_capability_stats`` read, the remedy LLM/DB arm, and the ``drive_backoff`` ledger). Everything
between — the §6.4 projection, concern minting, arbitration, ``select_relief_action`` routing,
``_handle_drive_intent`` dispatch, ``_do_improve_capability``, and ``_record_competence_attempt`` —
runs for real.

Proves the full loop:
  weak capabilities → projection mints ``is_contract`` competence/capability concerns → competence
  WINS the arbiter and fires ``improve_capability`` (NOT the legacy ``extract``) → the dispatch
  delegates to the remedy arm with the named capability → the attempt is recorded to backoff and the
  concern is suspended from re-firing → on VERIFIED recovery (mean_task_success back above threshold)
  the projection discharges (authorized resolve) AND clears the backoff row.
Plus the I5 guard end-to-end: an LLM outage (remedy → ``error``) is a NON-attempt (admission delay,
never exponential futility), and the concern honestly persists.

This is the reproducible, CI-locked proof behind graduating ``NMEM_SYM_DRIVES_CONTRACT_COMPETENCE``,
and the regression lock protecting the contract through the ongoing Phase-2 drive refactor — in
particular, the registry's inert ``kind_relief={'capability':'extract'}`` placeholder must never win
over the ``is_contract → improve_capability`` short-circuit (test_competence_full_lifecycle asserts the
fired action is ``improve_capability``, which goes RED the moment that guard is removed).

NOTE on granularity: we drive ``_refresh_competence_projection()`` then ``_drives.tick(dt)`` directly
rather than the whole ``tick_drives`` — that exercises the real projection + arbiter + dispatch
(the contract's entire surface) without the unrelated temporal/curiosity/emotion/meta-arbiter
machinery that ``tick_drives`` also runs. ``tick()`` invokes the registered intent handler itself.
"""
import time
from datetime import datetime, timedelta, timezone

import pytest
from unittest.mock import AsyncMock

from nmem_sym import config as sym_config
from nmem_sym import drive_backoff as _bo
from nmem_sym import remedy
from nmem_sym.bridge import SymbolBridge
from nmem_sym.concerns import concern_key
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph

pytestmark = pytest.mark.asyncio


def _cap_concern(b, cap):
    return b._drives.concerns.get(concern_key("competence", "capability", {"capability": cap}))


def _set_caps(b, caps: dict):
    """Point the projection's self_capability_stats read at `caps` (capability -> mean_task_success)."""
    b._graph.pool.fetch = AsyncMock(return_value=[
        {"capability": c, "mean_task_success": r} for c, r in caps.items()])


def _set_caps_and_workarounds(b, caps: dict, workarounds: list, available=None,
                              resolved_age_days=1.0):
    """Route the projection's three reads: self_capability_stats (→ `caps`), the T075 worked-around
    goals read, and the registry-availability read (→ `available` actuator names; defaults to the alts).
    `workarounds` = list of (for_capability, alt) or (for_capability, alt, reason). The mock mirrors the
    real query's recency + reason WHERE (only recent competence-reason rows come back), and stamps each
    row's resolved_at at `resolved_age_days` ago."""
    ttl = sym_config.settings.competence_workaround_ttl_days
    avail = available if available is not None else [w[1] for w in workarounds]
    ts = datetime.now(timezone.utc) - timedelta(days=resolved_age_days)
    recent = resolved_age_days < ttl

    async def _fetch(sql, *a):
        if "self_capability_stats" in sql:
            return [{"capability": c, "mean_task_success": r} for c, r in caps.items()]
        if "source_type = 'workaround'" in sql:
            rows = []
            for w in workarounds:
                fc, alt = w[0], w[1]
                reason = w[2] if len(w) > 2 else "competence"
                if recent and reason == "competence":       # mirror the query's recency + reason WHERE
                    rows.append({"for_cap": fc, "alt": alt, "resolved_at": ts})
            return rows
        if "capability_registry" in sql:
            return [{"name": n} for n in avail]
        return []
    b._graph.pool.fetch = _fetch


def _suspended(b, cap):
    """True iff the competence concern for `cap` exists but is currently suspended (backed off)."""
    c = _cap_concern(b, cap)
    return c is not None and (c.suspended_until or 0) > time.time()


async def test_worked_around_capability_is_suspended(e2e, monkeypatch):
    """T075: a weak capability with a durable available workaround is MINTED but SUSPENDED (backed off,
    not resolved/discharged) — pressure stops while the coverage holds; the concern still exists."""
    b = e2e
    _set_caps_and_workarounds(b, {"decompose": 0.1, "plan_multistep": 0.1},
                              [("decompose", "repo_search")])
    await b._refresh_competence_projection()
    assert _suspended(b, "decompose")                          # covered → suspended (present, backed off)
    c2 = _cap_concern(b, "plan_multistep")
    assert c2 is not None and not (c2.suspended_until or 0)     # no workaround → firing-eligible


async def test_existing_concern_suspended_when_workaround_appears(e2e, monkeypatch):
    """T075: an already-firing competence concern gets suspended once a durable workaround appears."""
    b = e2e
    _set_caps_and_workarounds(b, {"decompose": 0.1}, [])        # weak, no workaround yet
    await b._refresh_competence_projection()
    assert not _suspended(b, "decompose")                      # firing-eligible
    _set_caps_and_workarounds(b, {"decompose": 0.1}, [("decompose", "repo_search")])
    await b._refresh_competence_projection()
    assert _suspended(b, "decompose")                          # now suspended


async def test_stale_workaround_re_fires_to_revalidate(e2e, monkeypatch):
    """T075: once the workaround is older than competence_workaround_ttl_days its coverage is stale →
    the concern re-fires (no longer suspended) so the drive re-validates / seeks a real fix."""
    b = e2e
    _set_caps_and_workarounds(b, {"decompose": 0.1}, [("decompose", "repo_search")],
                              resolved_age_days=10.0)           # > ttl (7d default) → excluded by recency
    await b._refresh_competence_projection()
    assert not _suspended(b, "decompose")                      # stale coverage → firing-eligible again


async def test_workaround_via_unavailable_alt_still_pressures(e2e, monkeypatch):
    """T075 (codex): an alt that has become UNAVAILABLE (actuator lost access) does not cover cap —
    availability is checked independently, else the concern stays wrongly suspended after the route died."""
    b = e2e
    _set_caps_and_workarounds(b, {"decompose": 0.1}, [("decompose", "repo_search")],
                              available=[])                     # repo_search NOT currently available
    await b._refresh_competence_projection()
    assert not _suspended(b, "decompose")


async def test_maintain_reason_workaround_does_not_suspend_competence(e2e, monkeypatch):
    """T075 (codex P3): a MAINTAIN-drive workaround (reason='maintain') must not relieve a COMPETENCE
    concern — the query filters reason='competence'."""
    b = e2e
    _set_caps_and_workarounds(b, {"decompose": 0.1}, [("decompose", "repo_search", "maintain")])
    await b._refresh_competence_projection()
    assert not _suspended(b, "decompose")                      # maintain workaround → competence unaffected


async def test_workaround_suspend_flag_off_still_pressures(e2e, monkeypatch):
    """T075: with the feature off, a worked-around cap is ignored (pre-T075 improve-or-backoff-only)."""
    monkeypatch.setattr(sym_config.settings, "competence_workaround_suspend", False)
    b = e2e
    _set_caps_and_workarounds(b, {"decompose": 0.1}, [("decompose", "repo_search")])
    await b._refresh_competence_projection()
    assert not _suspended(b, "decompose")                      # feature off → workaround ignored


@pytest.fixture
def e2e(monkeypatch):
    # Full contract + the relief-engine wiring the arbiter needs to route a fired competence concern.
    monkeypatch.setattr(sym_config.settings, "drives_contract_competence", True)
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "self_capability_enabled", True)
    monkeypatch.setattr(sym_config.settings, "self_model_limitation_threshold", 0.3)
    monkeypatch.setattr(sym_config.settings, "competence_min_samples", 3)
    # External I/O edges — the ONLY things mocked. Defaults: no prior suspensions / rows.
    monkeypatch.setattr(_bo, "load_suspensions", AsyncMock(return_value={}))
    monkeypatch.setattr(_bo, "active_targets", AsyncMock(return_value=set()))
    monkeypatch.setattr(_bo, "clear", AsyncMock())
    monkeypatch.setattr(_bo, "record_non_attempt", AsyncMock())
    b = SymbolBridge(make_mock_graph())
    b._drives = DriveAccumulator()
    b._drives.on_intent(b._handle_drive_intent)   # wire dispatch exactly as connect() does
    return b


async def test_competence_full_lifecycle(e2e, monkeypatch):
    b = e2e
    remedy_calls = []
    async def fake_remedy(pool, embedder, *, backends, model, agent_id, capability,
                          reason="competence", benefit_floor=0.0, timeout_s=8.0):
        remedy_calls.append({"capability": capability, "benefit_floor": benefit_floor})
        return f"workaround:{capability}-alt"
    monkeypatch.setattr(remedy, "apply_capability_remedy", fake_remedy)
    rec = AsyncMock(return_value={"next_retry_at": 9e12})
    monkeypatch.setattr(_bo, "record_no_match", rec)

    # 1) INTAKE: two weak capabilities (0.1 → 0.9 pressure each; saturating-sum aggregate 1.8 clears
    #    competence's 1.0 firing threshold — a single mild weak cap at <=1.0 would NOT fire).
    _set_caps(b, {"decompose": 0.1, "plan_multistep": 0.1})
    await b._refresh_competence_projection()
    c1 = _cap_concern(b, "decompose")
    assert c1 is not None and c1.is_contract and c1.resolve_on_action is False
    assert _cap_concern(b, "plan_multistep") is not None

    # 2) ARBITRATION + DISPATCH: competence wins the winner-take-all arbiter and fires
    #    improve_capability (NOT the legacy 'extract') — the is_contract route, through the real
    #    select_relief_action + _handle_drive_intent.
    intents = await b._drives.tick(1.0)
    fired = [i for i in intents if i.drive_name == "competence"]
    assert fired, "competence should win the arbiter with aggregate 1.8 vs idle peers"
    assert fired[0].action == "improve_capability"          # RED if the is_contract guard regresses

    # 3) ACTION: the dispatch delegated to the remedy arm with the named weak capability + a
    #    pressure-derived benefit_floor (pressure * competence_benefit_scale).
    assert remedy_calls, "improve_capability must delegate to remedy.apply_capability_remedy"
    assert remedy_calls[0]["capability"] in ("decompose", "plan_multistep")
    assert remedy_calls[0]["benefit_floor"] > 0

    # 4) BACKOFF: a real remedy response recorded the attempt (exponential suspend), NOT a non-attempt.
    rec.assert_awaited()
    _bo.record_non_attempt.assert_not_awaited()

    # 5) VERIFIED RECOVERY (I1): both capabilities recover above threshold → the projection discharges
    #    the contract concerns via an AUTHORIZED resolve AND clears their backoff rows — driven by the
    #    source measurements, independent of any in-memory concern (the restart-safe path).
    clr = AsyncMock(); monkeypatch.setattr(_bo, "clear", clr)
    monkeypatch.setattr(_bo, "active_targets",
                        AsyncMock(return_value={"decompose", "plan_multistep"}))
    _set_caps(b, {"decompose": 0.9, "plan_multistep": 0.9})
    await b._refresh_competence_projection()
    assert _cap_concern(b, "decompose") is None
    assert _cap_concern(b, "plan_multistep") is None        # discharged only on VERIFIED recovery
    assert clr.await_count == 2                             # both ledger rows cleared


async def test_llm_outage_fires_but_is_non_attempt(e2e, monkeypatch):
    """End-to-end I5 guard: a transient LLM outage (remedy → 'error', per the infra-error fix) fires
    the action but is a NON-attempt — admission delay, never exponential futility — and the concern
    honestly persists (no false discharge)."""
    b = e2e
    monkeypatch.setattr(remedy, "apply_capability_remedy", AsyncMock(return_value="error"))
    rec = AsyncMock(return_value={"next_retry_at": 9e12})
    monkeypatch.setattr(_bo, "record_no_match", rec)

    _set_caps(b, {"decompose": 0.0, "plan_multistep": 0.1})   # 1.0 + 0.9 aggregate → fires
    await b._refresh_competence_projection()
    intents = await b._drives.tick(1.0)
    fired = [i for i in intents if i.drive_name == "competence"]
    assert fired and fired[0].action == "improve_capability"

    # the outage is charged as a non-attempt (I5): admission delay, NOT exponential futility
    _bo.record_non_attempt.assert_awaited()
    rec.assert_not_awaited()
    # the need honestly persists — nothing discharged it (deferred-outward; no verified recovery)
    assert _cap_concern(b, "decompose") is not None


async def test_projection_skipped_without_relief_engine(e2e, monkeypatch):
    """codex astra / graduation guard: the is_contract → improve_capability route exists ONLY under the
    relief engine (select_relief_action). With the engine OFF the static DRIVE_ACTIONS map would route
    competence to legacy 'extract' — no _do_improve_capability, no backoff → an unbounded extract loop.
    So with drives_contract_competence default-on, tick_drives must SKIP the projection when the engine
    is off (no standing concerns minted → legacy diffuse competence, byte-identical). The projection is
    likewise skipped without self_capability_enabled (its source table is created lazily by capability
    tracking) — the fixture sets it on, so this test isolates the relief-engine gate."""
    from unittest.mock import AsyncMock
    b = e2e
    _set_caps(b, {"decompose": 0.08, "plan_multistep": 0.08})
    spy = AsyncMock()
    monkeypatch.setattr(b, "_refresh_competence_projection", spy)

    # engine OFF → projection NOT run (even though the contract flag is on + weak caps present)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", False)
    await b.tick_drives(0.1)
    spy.assert_not_awaited()

    # engine ON → projection runs
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    await b.tick_drives(0.1)
    spy.assert_awaited()
