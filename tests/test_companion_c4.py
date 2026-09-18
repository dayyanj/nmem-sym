"""Companion C4 — caring candor (with a mechanical floor) + intimacy pacing.

Two "how to relate" completions (design §2.8/§2.9/§3):
  * the composer's CANDOR stance (pending._candor_band) driven by companion_candor_vs_affirmation,
    CLAMPED at a named floor (pending._CANDOR_FLOOR) so it is never pure flattery — the §3
    candor-floor invariant made mechanical (the C1-review requirement);
  * INTIMACY PACING — closeness (intimacy_level) deepens slowly on a MUTUAL (warm-reciprocated)
    exchange (relational_budget.deepen_intimacy, wired in _integrate_relate_reciprocation), never
    from one-sided outreach, and the composer gates disclosure on the current level (no over-intimacy).
"""
import json
from types import SimpleNamespace

import pytest

from nmem_sym import config as cfg
from nmem_sym import pending
from nmem_sym import relational_budget as rb
from nmem_sym import relationships as R
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph
from tests.test_companion_c2a import RelPool, _thread_intent
from tests.test_companion_c2b import RelPendPool


# ── candor stance + mechanical floor (pure) ──────────────────────────────────────

def test_candor_band_moves_with_the_knob():
    assert pending._candor_band(0.9) != pending._candor_band(0.55) != pending._candor_band(0.1)
    assert "candid" in pending._candor_band(0.9)          # high → willing to say the honest thing


def test_candor_bands_distinguish_the_three_presets():
    """Finding-2 regression: the three temperament candor values (warm 0.5, balanced 0.55, reserved
    0.6) must read as DISTINCT stances, not collapse into one band."""
    presets = {pending._candor_band(0.5), pending._candor_band(0.55), pending._candor_band(0.6)}
    assert len(presets) == 3
    assert "candid" in pending._candor_band(0.6)          # reserved = most candid
    assert "flatter" in pending._candor_band(0.5)         # warm = most affirming (…"never flatter")


def test_candor_floor_has_teeth_and_forbids_flattery():
    """The floor is MECHANICAL, not decorative: the raw stance HAS a sub-floor flattery band, and the
    clamp in _candor_band makes it unreachable. Removing the clamp would change output."""
    assert 0.0 < pending._CANDOR_FLOOR < 0.5
    raw = pending._candor_stance(0.1)                     # below floor, unclamped → flattery band exists
    assert "what they want to hear" in raw
    assert pending._candor_band(0.1) != raw              # the clamp changes the output → real teeth
    # and NO input to the clamped band ever yields flattery (§3 invariant, mechanical)
    for c in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, None, -5.0, 9.0):
        assert "what they want to hear" not in pending._candor_band(c)


def test_relate_prompt_carries_candor_stance():
    sub = {"thread_summary": "the interview tomorrow", "candor": 0.9}
    p = pending._relate_prompt({"speech_act": "relate"}, "plain", sub, recipient_name="Alex")
    assert "candid" in p                                   # the high-candor stance reached the prompt


# ── intimacy pacing (pure) ───────────────────────────────────────────────────────

def test_deepen_intimacy_grows_slowly_and_caps():
    step = rb.deepen_intimacy(0.0, 1.0)                    # full pacing → one _INTIMACY_STEP
    assert step == pytest.approx(rb._INTIMACY_STEP)
    assert rb.deepen_intimacy(0.0, 0.0) == 0.0             # no pacing → no growth
    assert rb.deepen_intimacy(0.5, 0.35) > 0.5            # grows
    assert rb.deepen_intimacy(0.99, 1.0) == 1.0           # capped at 1.0
    # slow: reserved pacing takes many mutual exchanges to open up
    x = 0.0
    for _ in range(5):
        x = rb.deepen_intimacy(x, 0.2)
    assert x < 0.34                                        # still "not close yet" after 5 warm replies


# ── bridge wiring ────────────────────────────────────────────────────────────────

@pytest.fixture
def bridge_c4(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(cfg.settings, "concerns_enabled", True)
    monkeypatch.setattr(cfg.settings, "drives_relief_engine", True)
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    monkeypatch.setattr(R, "_table_ready", False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPendPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    assert b.effective_owner() == ""
    return b, pool


@pytest.mark.asyncio
async def test_minted_relate_carries_candor_from_temperament(bridge_c4):
    b, pool = bridge_c4
    await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._maybe_mint_relate(_thread_intent(summary="the interview"))
    relates = [r for r in pool.pending if r["speech_act"] == "relate"]
    assert len(relates) == 1
    sub = json.loads(relates[0]["substance"])
    # candor rode from the relationship's temperament snapshot into the stored substance (survives recompose)
    assert sub.get("candor") == pytest.approx(cfg.settings.companion_candor_vs_affirmation)


@pytest.mark.asyncio
async def test_warm_reply_deepens_intimacy(bridge_c4, monkeypatch):
    b, pool = bridge_c4
    monkeypatch.setattr(cfg.settings, "companion_intimacy_pacing", 0.5)
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice", intimacy_level=0.2)
    pool.by_id[9] = {"speech_act": "relate",
                     "substance": {"thread_id": "t_x", "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.8)   # WARM = mutual exchange
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.intimacy_level > 0.2                       # closeness deepened
    assert rel.intimacy_level == pytest.approx(0.2 + rb._INTIMACY_STEP * 0.5)


@pytest.mark.asyncio
async def test_cold_reply_cools_intimacy_not_deepens(bridge_c4, monkeypatch):
    """A cold (answered, unwarm) exchange ERODES closeness — §2.8 is reciprocal, not a one-way ratchet
    (Finding-3 regression). Floored at 0 so it never goes negative."""
    b, pool = bridge_c4
    monkeypatch.setattr(cfg.settings, "companion_intimacy_pacing", 0.5)
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice", intimacy_level=0.3)
    pool.by_id[9] = {"speech_act": "relate",
                     "substance": {"thread_id": "t_x", "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.0)   # COLD → cools
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.intimacy_level == pytest.approx(0.3 - rb._INTIMACY_STEP * 0.5)   # eroded, not grown


def test_cool_intimacy_floors_at_zero():
    assert rb.cool_intimacy(0.0, 1.0) == 0.0              # never negative
    assert rb.cool_intimacy(0.02, 1.0) == 0.0
