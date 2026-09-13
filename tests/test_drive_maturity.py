"""Phase 2 — §7.3b situational-maturity schedule.

Setpoints become a function of DEVELOPMENTAL STAGE (graph size × cumulative genuine discharges) +
per-drive discharge success, instead of fixed absolutes. All gated by ``drives_maturity_schedule``
(default OFF ⇒ byte-identical to the fixed setpoints). These tests cover:
  - the maturity signals the accumulator tracks (cumulative genuine discharges, per-drive success
    EWMA, graph-size hook, developmental stage);
  - the pure ``maturity_adjusted_setpoint`` schedule (novelty relaxes with maturity; coherence/
    competence rise; per-drive success feedback; clamped to the arbitration band);
  - the end-to-end effect through ``_arbitration_cap``, and that flag-OFF is unchanged.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym.drives import DriveAccumulator


@pytest.fixture
def acc(monkeypatch):
    """A default accumulator (always-on drives). Maturity flag toggled per-test."""
    return DriveAccumulator()


def _enable(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", True)


# ── Flag OFF ⇒ byte-identical to the fixed absolute setpoints ─────────────────────────────────

def test_flag_off_leaves_arbitration_cap_at_the_absolute_setpoint(acc, monkeypatch):
    """Default (flag OFF): _arbitration_cap returns the fixed setpoint, regardless of graph size /
    discharges / EWMA — no maturity modulation happens."""
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", False)
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    acc.on_graph_size(lambda: 10_000)         # very "mature" inputs …
    acc._genuine_discharges = 10_000
    nov = acc.drives["novelty"]
    assert acc._arbitration_cap("novelty", nov) == sym_config.settings.approach_novelty_setpoint


# ── Maturity signals the accumulator tracks ───────────────────────────────────────────────────

def test_record_discharge_counts_only_genuine_and_updates_ewma(acc, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_maturity_ewma_alpha", 0.5)
    base = sym_config.settings.drives_maturity_success_baseline
    assert acc._genuine_discharges == 0
    assert acc._discharge_ewma["competence"] == base

    acc._record_discharge("competence", 0.0)      # honest-0: no genuine credit
    assert acc._genuine_discharges == 0
    assert acc._discharge_ewma["competence"] == pytest.approx(0.5 * 0.0 + 0.5 * base)

    acc._record_discharge("competence", 1.0)      # genuine
    assert acc._genuine_discharges == 1
    # EWMA moved toward 1.0
    assert acc._discharge_ewma["competence"] > 0.5 * base


def test_graph_size_hook_and_fallback(acc):
    assert acc._graph_size() == 0                  # unregistered → newborn default
    acc.on_graph_size(lambda: 1234)
    assert acc._graph_size() == 1234

    def boom():
        raise RuntimeError("db down")
    acc.on_graph_size(boom)
    assert acc._graph_size() == 0                  # fail-safe → newborn


def test_developmental_stage_needs_both_graph_and_discharges(acc, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_maturity_graph_full", 1000)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_discharge_full", 100)

    acc.on_graph_size(lambda: 0)
    acc._genuine_discharges = 0
    assert acc._maturity_stage() == 0.0            # newborn

    acc.on_graph_size(lambda: 2000)                # graph saturated …
    acc._genuine_discharges = 0                    # … but no genuine work
    assert acc._maturity_stage() == 0.0            # product ⇒ still newborn

    acc.on_graph_size(lambda: 500)                 # half graph
    acc._genuine_discharges = 50                   # half discharges
    assert acc._maturity_stage() == pytest.approx(0.25)  # 0.5 × 0.5

    acc.on_graph_size(lambda: 5000)
    acc._genuine_discharges = 5000
    assert acc._maturity_stage() == 1.0            # both saturate → fully mature


# ── The pure schedule: direction + clamping + neutrality ──────────────────────────────────────

def _sp(name, base, stage, ewma):
    d = {"novelty": (0.7, 3.0), "coherence": (0.8, 3.0), "competence": (1.0, 3.0),
         "uncertainty": (0.9, 3.0)}
    thr, maxp = d[name]
    return reg.maturity_adjusted_setpoint(name, base, stage, ewma, thr, maxp)


def test_novelty_setpoint_high_early_relaxes_with_maturity(monkeypatch):
    base = sym_config.settings.approach_novelty_setpoint
    baseline = sym_config.settings.drives_maturity_success_baseline
    newborn = _sp("novelty", base, 0.0, baseline)
    mature = _sp("novelty", base, 1.0, baseline)
    assert newborn > mature, "novelty must be highest for a newborn"
    assert mature == pytest.approx(base), "at full maturity novelty returns to its base setpoint"


@pytest.mark.parametrize("name", ["coherence", "competence"])
def test_consolidation_drives_rise_with_maturity(name, monkeypatch):
    base = {"coherence": sym_config.settings.coherence_setpoint,
            "competence": sym_config.settings.competence_setpoint}[name]
    baseline = sym_config.settings.drives_maturity_success_baseline
    newborn = _sp(name, base, 0.0, baseline)
    mature = _sp(name, base, 1.0, baseline)
    assert mature > newborn, f"{name} setpoint must rise with maturity"
    assert newborn == pytest.approx(base), f"{name} starts at its base setpoint (stage 0)"


def test_per_drive_success_feedback_direction(monkeypatch):
    """Higher discharge-success EWMA ⇒ more headroom; churn (low EWMA) ⇒ throttled. Uses uncertainty
    (not stage-scheduled) at stage 0 to isolate the success term."""
    base = sym_config.settings.uncertainty_setpoint
    baseline = sym_config.settings.drives_maturity_success_baseline
    at_baseline = _sp("uncertainty", base, 0.0, baseline)
    successful = _sp("uncertainty", base, 0.0, 1.0)
    churning = _sp("uncertainty", base, 0.0, 0.0)
    assert at_baseline == pytest.approx(base), "EWMA at baseline ⇒ neutral (no adjustment)"
    assert successful > at_baseline
    assert churning < at_baseline


def test_schedule_clamps_into_the_arbitration_band(monkeypatch):
    """Extreme gains must not push the setpoint out of (threshold, max_pressure) — otherwise the cap
    would silently fall back to uncapped. The schedule clamps strictly inside the band."""
    monkeypatch.setattr(sym_config.settings, "drives_maturity_consolidate_gain", 100.0)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_success_gain", 100.0)
    sp = _sp("competence", sym_config.settings.competence_setpoint, 1.0, 1.0)
    assert 1.0 < sp < 3.0, sp
    assert sp == pytest.approx(3.0 - 1e-6)


# ── End-to-end through _arbitration_cap ───────────────────────────────────────────────────────

def test_arbitration_cap_reflects_maturity_when_enabled(acc, monkeypatch):
    """With the flag on, _arbitration_cap returns the maturity-adjusted setpoint (matching the pure
    schedule) — novelty high for a newborn, competence higher once mature."""
    _enable(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_graph_full", 1000)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_discharge_full", 100)
    baseline = sym_config.settings.drives_maturity_success_baseline

    # Newborn: stage 0.
    acc.on_graph_size(lambda: 0)
    acc._genuine_discharges = 0
    nov = acc.drives["novelty"]
    comp = acc.drives["competence"]
    nov_newborn = acc._arbitration_cap("novelty", nov)
    comp_newborn = acc._arbitration_cap("competence", comp)
    assert nov_newborn == pytest.approx(
        _sp("novelty", sym_config.settings.approach_novelty_setpoint, 0.0, baseline))
    assert nov_newborn > sym_config.settings.approach_novelty_setpoint  # boosted early

    # Mature: stage 1.
    acc.on_graph_size(lambda: 10_000)
    acc._genuine_discharges = 10_000
    nov_mature = acc._arbitration_cap("novelty", nov)
    comp_mature = acc._arbitration_cap("competence", comp)
    assert nov_mature < nov_newborn                                    # novelty relaxed
    assert comp_mature > comp_newborn                                  # competence consolidated


def test_enabling_maturity_coerces_honest_discharge(recwarn):
    """codex finding A: the maturity discharge-success signal is meaningless unless honest discharge
    is on (else tick() turns every non-raising handler, including a 0.0 no-op, into full success).
    Enabling the schedule must coerce honest discharge ON."""
    s = sym_config.SymSettings(drives_maturity_schedule=True, drives_honest_discharge=False)
    assert s.drives_honest_discharge is True


@pytest.mark.asyncio
async def test_pending_async_dispatch_not_sampled_as_failure(monkeypatch):
    """codex finding D: an async/outward dispatch returns 0 while host work is pending; the host
    reports the real outcome later via discharge(). Recording the pending 0 would double-sample
    (failure then success) and bias the drive's success EWMA below baseline for a drive that always
    succeeds. The pending dispatch must NOT be sampled; only the settled completion counts."""
    import nmem_sym.drives as dmod
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", ["explore"])  # novelty → async
    baseline = sym_config.settings.drives_maturity_success_baseline
    acc = DriveAccumulator()

    async def host_dispatch(_intent):
        return 0.0                       # dispatch acknowledges; real work is pending on the host

    acc.on_intent(host_dispatch)
    clk = [10_000.0]
    monkeypatch.setattr(dmod.time, "monotonic", lambda: clk[0])
    acc.drives["novelty"].pressure = 2.0
    await acc.tick(0.0)
    assert acc._genuine_discharges == 0, "pending async dispatch must not count as a genuine discharge"
    assert acc._discharge_ewma["novelty"] == baseline, "pending dispatch must not sample the EWMA"

    await acc.discharge("novelty", outcome_strength=1.0)   # host reports genuine completion
    assert acc._genuine_discharges == 1
    assert acc._discharge_ewma["novelty"] > baseline


@pytest.mark.asyncio
async def test_aging_overcomes_maturity_raised_setpoint(monkeypatch):
    """codex finding I — the two Phase-2 features together: a maturity-RAISED competence setpoint
    (~2.8 at full maturity, above the old fixed 2.0) must still be overtakeable by a chronically
    out-competed closed-loop drive. The aging bound is the right-of-way ceiling (via _rank_ceiling),
    not the old 2.0, so maturity does not silently reintroduce starvation."""
    import nmem_sym.drives as dmod
    from collections import Counter
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", True)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_success_gain", 0.0)  # isolate stage
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_graph_full", 100)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_discharge_full", 100)
    a = DriveAccumulator()
    a.on_graph_size(lambda: 1000)      # saturate the graph half …
    a._genuine_discharges = 1000       # … and the discharge half ⇒ stage 1 (mature)
    comp = a.drives["competence"]
    assert a._arbitration_cap("competence", comp) > 2.0, "maturity should raise competence's setpoint"

    async def noop(_i):
        return 0.0
    a.on_intent(noop)
    clk = [10_000.0]
    monkeypatch.setattr(dmod.time, "monotonic", lambda: clk[0])
    comp.pressure = 3.0
    a.drives["uncertainty"].pressure = 1.2
    wins: Counter = Counter()
    for _ in range(40):
        intents = await a.tick(0.0)
        if intents:
            wins[intents[0].drive_name] += 1
        clk[0] += 100.0
    assert wins["uncertainty"] > 0, (
        f"aging must overcome the maturity-raised competence setpoint — no starvation: {dict(wins)}")


@pytest.mark.asyncio
async def test_terminal_competence_remedy_recorded_as_churn(monkeypatch):
    """codex finding Y: tick() skips competence/capability recording (deferred) and the projection
    credits verified recovery, so a TERMINAL unsuccessful remedy ('capability_gap'/'not_worth_it') —
    which launches no recovering work — must be recorded as churn HERE, or repeated un-remediable
    attempts would never lower competence's success EWMA. Deferred work ('workaround') is NOT recorded
    (its recovery is credited later at the projection)."""
    from unittest.mock import AsyncMock
    from tests.test_bridge import make_mock_graph
    from nmem_sym.bridge import SymbolBridge
    from nmem_sym.drives import Intent
    from nmem_sym import remedy

    bridge = SymbolBridge(make_mock_graph())
    bridge._drives = DriveAccumulator()
    monkeypatch.setattr(bridge, "_record_competence_attempt", AsyncMock(return_value=None))
    baseline = sym_config.settings.drives_maturity_success_baseline
    intent = Intent(drive_name="competence", action="improve_capability", pressure=1.5,
                    context={"target": {"ref": {"capability": "sql_joins"}}})

    # Deferred work (workaround): recovery is credited later at the projection → NOT recorded here.
    monkeypatch.setattr(remedy, "apply_capability_remedy", AsyncMock(return_value="workaround"))
    await bridge._do_improve_capability(intent)
    assert bridge._drives._discharge_ewma["competence"] == baseline
    assert bridge._drives._genuine_discharges == 0

    # Terminal failure (SUFFIXED 'not_worth_it:<cap>', the real return shape): matched on the tag
    # prefix → recorded as churn (EWMA drops). Regression for the suffix-miss codex caught.
    monkeypatch.setattr(remedy, "apply_capability_remedy",
                        AsyncMock(return_value="not_worth_it:sql_joins"))
    await bridge._do_improve_capability(intent)
    assert bridge._drives._discharge_ewma["competence"] < baseline
    assert bridge._drives._genuine_discharges == 0   # churn is not a genuine discharge


def test_maturity_snapshot_restore_roundtrip(acc):
    """codex finding II — the developmental signals survive a restart. snapshot()/restore_maturity()
    round-trip the cumulative genuine-discharge count + per-drive EWMA; restore is defensive against
    unknown drives and malformed values (a mature persisted graph must not revert to newborn)."""
    acc._genuine_discharges = 42
    acc._discharge_ewma["competence"] = 0.9
    snap = acc.maturity_snapshot()

    fresh = DriveAccumulator()
    fresh.restore_maturity(snap["genuine_discharges"], snap["discharge_ewma"])
    assert fresh._genuine_discharges == 42
    assert fresh._discharge_ewma["competence"] == 0.9

    # Unknown drive ignored; malformed values leave state unchanged (no crash).
    fresh.restore_maturity(7, {"nonexistent_drive": 0.5})
    assert fresh._genuine_discharges == 7
    assert "nonexistent_drive" not in fresh._discharge_ewma
    fresh.restore_maturity("bad", {"competence": "bad"})
    assert fresh._genuine_discharges == 7                      # unchanged
    assert fresh._discharge_ewma["competence"] == 0.9          # unchanged


def test_maturity_never_uncaps_a_capped_drive(acc, monkeypatch):
    """Even with the maturity schedule on and extreme gains, a capped drive stays capped (< max) —
    the clamp keeps the sanity gate passing, so it never silently reverts to uncapped."""
    _enable(monkeypatch)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_consolidate_gain", 100.0)
    acc.on_graph_size(lambda: 10_000)
    acc._genuine_discharges = 10_000
    comp = acc.drives["competence"]
    cap = acc._arbitration_cap("competence", comp)
    assert comp.params.threshold < cap < comp.params.max_pressure
