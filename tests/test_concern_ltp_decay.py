"""#6 — LTP-coupled drive-decay cap: a concern whose target path shows recent success-gated potentiation
decays slower, so a drive powering productive learning isn't eroded away mid-learning.

Pure ConcernStore units over set_ltp_protection + decay_all. Rumination-safety (the productive set is built
only from CONFIRMED prediction paths) lives in the bridge query; here we verify the decay mechanics, the
clamp/floor (a protected drive never becomes immortal), and that it's off by default (byte-identical).
"""
import pytest

from nmem_sym.concerns import ConcernStore, concern_key, Concern


def _store(floor=0.05, cap=50, decay=0.1):
    return ConcernStore(floor=floor, max_per_drive=cap, decay_rate=decay)


def test_concern_target_label_extraction():
    assert ConcernStore._concern_target_label(
        Concern("novelty", "region", {"region": "Chemistry"})) == "chemistry"
    assert ConcernStore._concern_target_label(
        Concern("novelty", "node", {"node_label": "Black Hole"})) == "black hole"
    assert ConcernStore._concern_target_label(
        Concern("novelty", "node", {"label": "x"})) == "x"
    assert ConcernStore._concern_target_label(
        Concern("coherence", "hypothesis", {"hypothesis_id": 5})) is None   # no label target → never protected


def test_off_by_default_is_byte_identical():
    a, b = _store(), _store()
    for s in (a, b):
        s.reinforce("novelty", "region", {"region": "chem"}, 0.5, "", 3.0)
    b.set_ltp_protection([], 1.0)                      # explicit no-op
    a.decay_all(dt=1.0)
    b.decay_all(dt=1.0)
    ka = concern_key("novelty", "region", {"region": "chem"})
    assert a.get(ka).pressure == pytest.approx(b.get(ka).pressure)


def test_protected_concern_decays_slower_than_unprotected():
    s = _store(floor=0.05, decay=0.1)
    s.reinforce("novelty", "region", {"region": "chemistry"}, 0.5, "", 3.0)   # productive (in LTP)
    s.reinforce("novelty", "region", {"region": "idle"}, 0.5, "", 3.0)        # not learning
    s.set_ltp_protection(["chemistry"], 0.5)          # half-speed decay for the productive one
    s.decay_all(dt=1.0)
    prot = s.get(concern_key("novelty", "region", {"region": "chemistry"})).pressure
    norm = s.get(concern_key("novelty", "region", {"region": "idle"})).pressure
    assert prot == pytest.approx(0.45)                 # 0.5 - 0.1*0.5
    assert norm == pytest.approx(0.40)                 # 0.5 - 0.1
    assert prot > norm


def test_modifier_clamped_high_is_noop():
    s = _store(decay=0.1)
    s.reinforce("novelty", "region", {"region": "chem"}, 0.5, "", 3.0)
    s.set_ltp_protection(["chem"], 5.0)               # >1 clamped to 1.0 → no slowdown
    s.decay_all(dt=1.0)
    assert s.get(concern_key("novelty", "region", {"region": "chem"})).pressure == pytest.approx(0.40)


def test_protected_concern_still_decays_to_floor_not_immortal():
    # Even at the smallest modifier, a protected drive must still decay away (never a non-decaying
    # fixation source) — the modifier is floored above 0.
    s = _store(floor=0.05, decay=0.1)
    s.reinforce("novelty", "region", {"region": "chem"}, 0.5, "", 3.0)
    s.set_ltp_protection(["chem"], 0.0)               # floored to 0.01, not 0
    for _ in range(2000):
        s.decay_all(dt=1.0)
    assert s.count() == 0                              # eventually evicted → not immortal


def test_unmatched_label_not_protected():
    s = _store(decay=0.1)
    s.reinforce("novelty", "region", {"region": "chem"}, 0.5, "", 3.0)
    s.set_ltp_protection(["something_else"], 0.5)     # chem not in set → normal decay
    s.decay_all(dt=1.0)
    assert s.get(concern_key("novelty", "region", {"region": "chem"})).pressure == pytest.approx(0.40)
