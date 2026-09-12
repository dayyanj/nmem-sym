"""A7 — the affective-integrity layer (guilt / shame / pride).

Unit-covers the parts that don't need a DB: the guilt DRIVE wiring, reckon routing, the
conscience-gated self-deception choice math, and the config dependency/invariant. The DB-bound
pieces (_self_deceive's blatancy query, _do_reckon's honest re-reconcile + clawback restore) are
validated live, as reconcile was.
"""
import types
import pytest

from nmem_sym import config as sym_config
from nmem_sym.concerns import Concern, concern_key
from nmem_sym.drives import DriveAccumulator
from nmem_sym.relief import select_relief_action, RECKON, RECONCILE, RELIEF_ACTIONS


# ── routing ──────────────────────────────────────────────────────────────

def test_reckon_is_a_relief_action_and_dreamstate_still_isnt():
    assert RECKON in RELIEF_ACTIONS
    assert "dreamstate" not in RELIEF_ACTIONS


def test_guilt_and_papered_over_route_to_reckon():
    assert select_relief_action("guilt", None).action == RECKON            # diffuse guilt
    c = Concern(drive="guilt", target_kind="papered_over", target_ref={"hypothesis_id": 1})
    assert select_relief_action("guilt", c).action == RECKON               # object-bound
    # coherence still reconciles — the affective fork lives INSIDE reconcile, not the selector
    assert select_relief_action("coherence", None).action == RECONCILE


# ── the guilt drive is config-gated ──────────────────────────────────────

def _affective_settings(monkeypatch, on=True):
    monkeypatch.setattr(sym_config.settings, "concerns_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", on)


def test_guilt_drive_present_only_when_affective_on(monkeypatch):
    _affective_settings(monkeypatch, on=True)
    assert "guilt" in DriveAccumulator().drives
    _affective_settings(monkeypatch, on=False)
    assert "guilt" not in DriveAccumulator().drives


def test_guilt_drive_lingers_no_passive_drift(monkeypatch):
    _affective_settings(monkeypatch, on=True)
    g = DriveAccumulator().drives["guilt"]
    assert g.params.decay_rate <= 0.0005          # near-zero: guilt lingers
    assert g.passive_rate == 0.0                   # never accrues from idleness


# ── guilt concern fires reckon and discharges ────────────────────────────

@pytest.mark.asyncio
async def test_papered_over_concern_fires_reckon_and_discharges(monkeypatch):
    """A 'papered_over' guilt concern over threshold makes the guilt drive fire → 'reckon' targets
    it → the handler discharges it. This is the end-to-end drive wiring (no bridge/DB)."""
    _affective_settings(monkeypatch, on=True)
    acc = DriveAccumulator()
    ref = {"hypothesis_id": 1, "_orig_kind": "hypothesis"}
    acc.concerns.reinforce("guilt", "papered_over", ref, 1.0, "papered over hypothesis", 3.0)
    key = concern_key("guilt", "papered_over", ref)

    reckoned = []

    async def handler(intent):
        if intent.action == "reckon":
            k = (intent.context.get("target") or {}).get("key")
            reckoned.append(k)
            acc.concerns.resolve(k)               # simulate _do_reckon discharging the guilt concern
            return 1.0
        return None

    acc.on_intent(handler)
    await acc.tick(dt=0.0)

    assert reckoned == [key]                        # guilt fired → reckon on the papered-over item
    assert acc.concerns.get(key) is None            # discharged


# ── the conscience-gated self-deception choice ───────────────────────────

def _fake_bridge():
    """Minimal stand-in exposing just what _should_self_deceive reads. Binds the real
    _effective_conscience (which _should_self_deceive delegates to) so the refactor is exercised."""
    from nmem_sym.bridge import SymbolBridge
    coh = types.SimpleNamespace(params=types.SimpleNamespace(max_pressure=3.0))
    fake = types.SimpleNamespace(_drives=types.SimpleNamespace(drives={"coherence": coh}),
                                 _emotion=None)
    fake._effective_conscience = SymbolBridge._effective_conscience.__get__(fake)
    return fake


def test_should_self_deceive_extremes(monkeypatch):
    from nmem_sym.bridge import SymbolBridge
    fake = _fake_bridge()
    monkeypatch.setattr(sym_config.settings, "self_deception_temptation_gain", 1.0)
    # conscience 1.0 → p=0 → never self-deceives, even at max pressure
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 1.0)
    assert SymbolBridge._should_self_deceive(fake, 3.0) is False
    # conscience 0.0, pressure == max, gain 1.0 → p=1.0 → always (random() < 1.0)
    monkeypatch.setattr(sym_config.settings, "drives_conscience", 0.0)
    assert SymbolBridge._should_self_deceive(fake, 3.0) is True
    # zero pressure → p=0 → never, regardless of conscience
    assert SymbolBridge._should_self_deceive(fake, 0.0) is False


# ── config dependency + invariant ────────────────────────────────────────

def test_affective_coerces_relief_engine_and_honest():
    from nmem_sym.config import SymSettings
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = SymSettings(drives_affective_integrity=True,
                        drives_relief_engine=False, drives_honest_discharge=False)
    assert s.drives_affective_integrity
    assert s.drives_relief_engine and s.drives_honest_discharge      # both coerced on


def test_affective_coerces_concerns_enabled():
    """Guilt is carried by concerns, so affective integrity must coerce concerns_enabled on —
    otherwise the layer silently no-ops (codex)."""
    from nmem_sym.config import SymSettings
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = SymSettings(drives_affective_integrity=True, concerns_enabled=False)
    assert s.concerns_enabled is True


def test_guilt_does_not_decay_away_others_do():
    """A durable guilt concern does NOT decay away (with ferment off it holds steady; it never
    evaporates like a normal concern), while ordinary concerns decay at the global rate (codex P1)."""
    from nmem_sym.concerns import ConcernStore, concern_key
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1,
                     drive_decay_overrides={"guilt": 0.0002})   # ferment off (rate 0) → holds
    s.reinforce("guilt", "papered_over", {"h": 1}, 0.2, "", 3.0)
    s.reinforce("coherence", "hypothesis", {"h": 2}, 0.2, "", 3.0)
    s.decay_all(dt=1.0)
    assert s.get(concern_key("guilt", "papered_over", {"h": 1})).pressure == pytest.approx(0.2)   # held (durable)
    assert s.get(concern_key("coherence", "hypothesis", {"h": 2})).pressure == pytest.approx(0.1, abs=1e-4)  # decayed


def test_scale_all_exempts_guilt_concerns():
    """Emotional suppression (scale_all) must NOT erase a guilt concern — you can't feel-good your
    way out of a conscience (codex)."""
    from nmem_sym.concerns import ConcernStore, concern_key
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1,
                     drive_decay_overrides={"guilt": 0.0002})
    s.reinforce("guilt", "papered_over", {"h": 1}, 0.2, "", 3.0)
    s.reinforce("coherence", "hypothesis", {"h": 2}, 0.8, "", 3.0)
    s.scale_all(0.1)                                   # emotion 'suppress'
    assert s.get(concern_key("guilt", "papered_over", {"h": 1})).pressure == pytest.approx(0.2)   # untouched
    assert s.get(concern_key("coherence", "hypothesis", {"h": 2})).pressure == pytest.approx(0.08)  # scaled


def test_guilt_concern_is_durable_not_decay_evicted():
    """A guilt obligation persists until RECKONED — it is never decay-evicted, even below the floor,
    so a lone below-threshold self-deception can't escape the clawback by decaying away (codex)."""
    from nmem_sym.concerns import ConcernStore, concern_key
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1,
                     drive_decay_overrides={"guilt": 0.0002})
    s.reinforce("guilt", "papered_over", {"h": 1}, 0.2, "", 3.0)
    s.reinforce("coherence", "hypothesis", {"h": 2}, 0.06, "", 3.0)
    s.decay_all(dt=1.0)
    assert s.get(concern_key("coherence", "hypothesis", {"h": 2})) is None    # normal concern evicted
    for _ in range(2000):                                                     # decay guilt well past floor
        s.decay_all(dt=1.0)
    g = s.get(concern_key("guilt", "papered_over", {"h": 1}))
    assert g is not None                                                      # DURABLE — still present
    assert g.pressure >= 0.05                                                 # clamped to a positive min
    # N outstanding obligations collectively accumulate toward the firing threshold (not zero)
    for i in range(20):
        s.reinforce("guilt", "papered_over", {"h": 100 + i}, 0.2, "", 3.0)
    for _ in range(2000):
        s.decay_all(dt=1.0)                                                   # decay them all to the min
    assert s.aggregate("guilt", 3.0) > 0.6                                    # accumulates past threshold
    # removable only by explicit resolution (a reckoning)
    s.resolve(concern_key("guilt", "papered_over", {"h": 1}))
    assert s.get(concern_key("guilt", "papered_over", {"h": 1})) is None


def test_guilt_ferments_toward_reckoning_threshold():
    """Outstanding guilt FESTERS — a lone below-threshold obligation slowly rises toward the ferment
    ceiling (above the firing threshold), so it eventually forces a reckoning and repays its
    clawback rather than sitting unscheduled forever (codex)."""
    from nmem_sym.concerns import ConcernStore, concern_key
    s = ConcernStore(floor=0.05, max_per_drive=50, decay_rate=0.1,
                     drive_decay_overrides={"guilt": 0.0002},
                     durable_ferment_rate=0.0005, durable_ferment_ceiling=0.7)
    s.reinforce("guilt", "papered_over", {"h": 1}, 0.2, "", 3.0)   # lone, below the 0.6 threshold
    for _ in range(2000):
        s.decay_all(dt=1.0)                                         # festers up, capped at the ceiling
    g = s.get(concern_key("guilt", "papered_over", {"h": 1}))
    assert g is not None and g.pressure == pytest.approx(0.7, abs=1e-3)   # reached ceiling > threshold


def test_guilt_debit_must_be_positive():
    from nmem_sym.config import SymSettings
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception):
            SymSettings(drives_affective_integrity=True, drives_relief_engine=True,
                        drives_honest_discharge=True, guilt_debit_base=0.0)


# ── §15 repayment-integrity fixes (D1 credit scope, D2 restore, liveness) ──────

@pytest.mark.asyncio
async def test_record_reckoning_credit_scope(monkeypatch):
    """§15/D1: reckoning credit is scoped so manufacturing-then-reckoning guilt can't farm self-model
    credit — 'resolved' → capability + pride; 'accepted' → pride only (no capability); 'moot' → neither."""
    import types
    from nmem_sym.bridge import SymbolBridge
    import nmem_sym.capability as capmod
    calls = {"cap": 0, "pride": 0}

    async def fake_cap(pool, capability, success, agent_id=None):
        assert capability == "honest_reckoning" and success is True
        calls["cap"] += 1
        return True

    async def fake_journal(content, *, title, tags):
        calls["pride"] += 1

    monkeypatch.setattr(capmod, "record_capability_outcome", fake_cap)
    monkeypatch.setattr(sym_config.settings, "reckon_pride_min_interval_s", 0.0)
    fake = types.SimpleNamespace(_graph=types.SimpleNamespace(pool=None), _last_pride_at=0.0)
    fake._affective_journal = fake_journal
    fake.effective_owner = lambda: "michelle"   # reckoning now keys on the canonical owner
    rec = SymbolBridge._record_reckoning.__get__(fake)

    await rec("resolved")
    assert (calls["cap"], calls["pride"]) == (1, 1)     # real work → both
    await rec("accepted")
    assert (calls["cap"], calls["pride"]) == (1, 2)     # honest acceptance → pride only, NO capability
    await rec("moot")
    assert (calls["cap"], calls["pride"]) == (1, 2)     # return to baseline → neither


def test_restore_coherence_concern_is_max_not_set(monkeypatch):
    """§15/D2: the clawback restores the suppressed residual via max(current, residual) — it must not
    wipe legitimate pressure intervening evidence added, and must raise a too-low concern up to it."""
    _affective_settings(monkeypatch, on=True)
    import types
    from nmem_sym.bridge import SymbolBridge
    from nmem_sym.concerns import concern_key
    acc = DriveAccumulator()
    fake = types.SimpleNamespace(_drives=acc)
    kind, ref = "hypothesis", {"hypothesis_id": 5}
    key = concern_key("coherence", kind, ref)
    maxp = acc.drives["coherence"].params.max_pressure
    # intervening evidence re-raised the contradiction to 2.0; the lie had banked only a 0.4 residual
    acc.concerns.reinforce("coherence", kind, ref, 2.0, "live pressure", maxp)
    assert SymbolBridge._restore_coherence_concern(fake, kind, ref, 0.4) is True
    assert acc.concerns.get(key).pressure == pytest.approx(2.0)      # NOT relieved down to 0.4
    # inverse: a concern below the residual is raised up to it (the suppressed amount restored)
    acc.concerns.resolve(key)
    acc.concerns.reinforce("coherence", kind, ref, 0.1, "small", maxp)
    assert SymbolBridge._restore_coherence_concern(fake, kind, ref, 0.4) is True
    assert acc.concerns.get(key).pressure == pytest.approx(0.4)


def test_ferment_liveness_guard_rejects_unreachable_repayment(monkeypatch):
    """§15.4: festering must be able to lift guilt ABOVE its firing threshold, else the debt is
    immortal-but-never-paid — DriveAccumulator construction fails fast on such a config."""
    _affective_settings(monkeypatch, on=True)
    monkeypatch.setattr(sym_config.settings, "guilt_ferment_ceiling", 0.5)   # ≤ guilt threshold (0.6)
    with pytest.raises(ValueError, match="ferment"):
        DriveAccumulator()
    monkeypatch.setattr(sym_config.settings, "guilt_ferment_ceiling", 0.7)
    monkeypatch.setattr(sym_config.settings, "guilt_ferment_rate", 0.0)       # never rises
    with pytest.raises(ValueError, match="ferment"):
        DriveAccumulator()
