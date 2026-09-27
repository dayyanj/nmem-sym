"""Follow-ups A + B — both default-off.

A (concern → valence/dominance, `emotion_concern_affect`): unresolved PROBLEM tension (stuck pursuits +
deficit-drive concern dissonance) drags valence DOWN (the "sting of a failed pursuit") and dominance
down GENTLY, so a stuck pursuit lands in FRUSTRATION ('persist' — agent with stakes) not anxiety.

B (non-credit relief seam): `Drive.relieve` via a new `DriveAccumulator.relax` / `bridge.relax_drive`
that does NOT credit maturity (unlike `discharge`). B1 fires it on a give-up/shelve; B2 leaks the
social drive's chronic floor. All gated; off → byte-identical.
"""
import asyncio
import pytest

from nmem_sym import config
from nmem_sym.drives import DriveAccumulator
from nmem_sym.interoception import Interoceptor
from nmem_sym import appraisal


@pytest.fixture
def acc(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    return DriveAccumulator()


class _ZeroPool:
    """fetchval → 0 so impasse_rate resolves to 0 (isolates the concern-peak half of problem_tension)."""
    async def fetchval(self, *a, **k):
        return 0

    async def fetchrow(self, *a, **k):
        return None

    async def fetch(self, *a, **k):
        return []


# ── A: problem_tension signal ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_problem_tension_reads_deficit_drives_not_appetitive(acc):
    # A coherence (deficit/dissonance) concern SHOULD raise problem_tension...
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 1}, 1.5, "x", 3.0)
    sig = await Interoceptor()._collect_signals(acc, _ZeroPool(), None)
    assert sig["problem_tension"] > 0.0
    coh_tension = sig["problem_tension"]

    # ...but a novelty (appetitive) concern of the same size must NOT (curiosity isn't a 'problem').
    acc2 = DriveAccumulator()
    if "novelty" in acc2.drives:
        acc2.concerns.reinforce("novelty", "curiosity_gap", {"topic": "y"}, 1.5, "x", 3.0)
        sig2 = await Interoceptor()._collect_signals(acc2, _ZeroPool(), None)
        assert sig2["problem_tension"] == pytest.approx(0.0), "novelty must be excluded"
    assert coh_tension > 0.0


@pytest.mark.asyncio
async def test_problem_tension_is_max_of_impasse_and_concern(acc, monkeypatch):
    # impasse_rate 1.0 (fetchval→1) should dominate even with no concern.
    class _OnePool(_ZeroPool):
        async def fetchval(self, *a, **k):
            return 1
    sig = await Interoceptor()._collect_signals(acc, _OnePool(), None)
    assert sig["impasse_rate"] == pytest.approx(1.0)
    assert sig["problem_tension"] == pytest.approx(1.0)   # max(impasse, concern) bounded at 1.0


# ── A: valence/dominance drag ────────────────────────────────────────────────

def _sig(pt):
    return {"somatic_marker_avg": 0.0, "prediction_accuracy": 0.5, "hypothesis_hit_rate": 0.2,
            "error_rate": 0.0, "obligation_reliability": 1.0, "guilt_pressure": 0.0,
            "myelination_ratio": 0.5, "verified_advancement_events": 2.0, "problem_tension": pt}


def test_concern_affect_off_is_byte_identical(monkeypatch):
    monkeypatch.setattr(config.settings, "emotion_concern_affect", False)
    io = Interoceptor()
    # problem_tension present but flag off → identical to problem_tension 0
    assert io._compute_valence(_sig(0.8)) == pytest.approx(io._compute_valence(_sig(0.0)))
    assert io._compute_dominance(_sig(0.8)) == pytest.approx(io._compute_dominance(_sig(0.0)))


def test_concern_affect_drags_valence_more_than_dominance(monkeypatch):
    io = Interoceptor()
    monkeypatch.setattr(config.settings, "emotion_concern_affect", False)
    v_off, d_off = io._compute_valence(_sig(0.6)), io._compute_dominance(_sig(0.6))
    monkeypatch.setattr(config.settings, "emotion_concern_affect", True)
    v_on, d_on = io._compute_valence(_sig(0.6)), io._compute_dominance(_sig(0.6))
    assert v_on < v_off                       # valence stung
    assert d_on < d_off                       # dominance dipped
    # valence drops MORE (frustration/persist, not anxiety/withdraw)
    assert (v_off - v_on) > (d_off - d_on)


def test_stakes_state_classifies_frustration_not_anxiety():
    """A stuck pursuit with lifted arousal + negative valence + RETAINED dominance → frustration
    ('persist'), the productive stakes state — not anxiety ('avoid')."""
    from nmem_sym.interoception import InteroceptiveState
    st = InteroceptiveState(valence=-0.4, arousal=0.7, dominance=0.7, energy=0.6, stability=0.6)
    cat, _intensity, action = appraisal._classify(st, None)
    assert cat == "frustration", f"expected frustration, got {cat}"
    assert action == "persist"


# ── B0/B1: non-credit relax vs crediting discharge ───────────────────────────

def test_relax_does_not_credit_maturity(acc):
    d = acc.drives["coherence"]; d.pressure = 1.0
    g0, ewma0 = acc._genuine_discharges, dict(acc._discharge_ewma)
    ok = asyncio.run(acc.relax("coherence", outcome_strength=0.5, diffuse=True))
    assert ok and d.pressure < 1.0                     # pressure dropped
    assert acc._genuine_discharges == g0               # maturity NOT credited
    assert acc._discharge_ewma == ewma0                # EWMA untouched


def test_discharge_still_credits_maturity(acc):
    """B0 golden path: the refactor kept discharge's crediting behaviour."""
    d = acc.drives["coherence"]; d.pressure = 1.0
    g0 = acc._genuine_discharges
    asyncio.run(acc.discharge("coherence", outcome_strength=1.0, diffuse=True))
    assert acc._genuine_discharges == g0 + 1           # genuine work still credited
    assert d.pressure < 1.0


def test_relax_concern_channel_no_credit(acc):
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 2}, 1.0, "x", 3.0)
    key = acc.concerns.top("coherence").key
    g0 = acc._genuine_discharges
    before = acc.concerns.aggregate("coherence", 3.0)
    ok = asyncio.run(acc.relax("coherence", outcome_strength=1.0, diffuse=False, concern_key=key))
    assert ok
    assert acc.concerns.aggregate("coherence", 3.0) < before   # concern relieved
    assert acc._genuine_discharges == g0                       # still no credit


def test_relax_unknown_drive_and_missing_concern(acc):
    assert asyncio.run(acc.relax("does_not_exist")) is False
    # named-but-absent concern → success no-op (mirrors discharge)
    assert asyncio.run(acc.relax("coherence", diffuse=False, concern_key="nope")) is True


def test_relax_concern_does_not_falsely_resolve(acc):
    """codex P2: a non-credit relax must NOT emit 'concern.resolved' (which the bridge would durably
    record as outcome='addressed') even when it drains the concern — no work was done."""
    resolved = []

    async def spy(info):
        resolved.append(info)
    acc.on_concern_resolved(spy)
    c = acc.concerns.reinforce("coherence", "edge_pair", {"id": 9}, 0.4, "x", 3.0)
    c.resolve_on_action = True                 # a CREDITED discharge at strength 1.0 WOULD resolve+emit
    asyncio.run(acc.relax("coherence", outcome_strength=1.0, diffuse=False, concern_key=c.key))
    assert resolved == []                       # relax stays silent — no false 'addressed'


def test_relax_skips_contract_concern(acc):
    """codex P2: a CONTRACT concern moves only by authorized settlement — a non-credit relax leaves it
    untouched."""
    c = acc.concerns.reinforce("coherence", "edge_pair", {"id": 10}, 1.0, "x", 3.0)
    c.is_contract = True
    before = acc.concerns.aggregate("coherence", 3.0)
    ok = asyncio.run(acc.relax("coherence", outcome_strength=1.0, diffuse=False, concern_key=c.key))
    assert ok
    assert acc.concerns.aggregate("coherence", 3.0) == pytest.approx(before)   # contract untouched


# ── B2: social floor leak ────────────────────────────────────────────────────

@pytest.fixture
def social_acc(monkeypatch):
    monkeypatch.setattr(config.settings, "companion_mode", True)   # build the social drive
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    return DriveAccumulator()


def test_social_floor_leak_caps_at_ceiling_no_credit(social_acc, monkeypatch):
    if "social" not in social_acc.drives:
        pytest.skip("social not built")
    monkeypatch.setattr(config.settings, "drives_social_floor_relief", True)
    monkeypatch.setattr(config.settings, "drives_social_floor_ceiling", 1.2)
    soc = social_acc.drives["social"]; soc.pressure = 2.99
    g0 = social_acc._genuine_discharges
    asyncio.run(social_acc.tick(dt=5.0, allow_fire=False))     # allow_fire=False isolates the leak
    assert soc.pressure <= 1.2 + 1e-6                          # leaked down to the ceiling
    assert soc.pressure > 0.0                                  # still elevated (signals a need)
    assert social_acc._genuine_discharges == g0               # NON-credit


def test_social_floor_leak_off_keeps_pin(social_acc, monkeypatch):
    if "social" not in social_acc.drives:
        pytest.skip("social not built")
    monkeypatch.setattr(config.settings, "drives_social_floor_relief", False)
    soc = social_acc.drives["social"]; soc.pressure = 2.99
    asyncio.run(social_acc.tick(dt=5.0, allow_fire=False))
    assert soc.pressure > 2.9                                  # byte-identical: still pinned high
