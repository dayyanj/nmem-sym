"""Companion C3 — presence budget + learned cadence + reciprocity ledger, wired into the bridge.

The anti-clinginess mechanics (§2.6/§4b/§4c) at the two chokepoints:
  * ``_maybe_mint_relate`` — the outreach GATE (cadence rhythm + presence-budget/initiative worth)
    and the on-send state update (raise cost, stamp contact, learn cadence).
  * ``_integrate_relate_reciprocation`` — the reply-quality update (warm → refund cost + earn
    reciprocity credit + stamp reciprocation; cold → erode credit, refund nothing).

Reuses the C2a in-memory fakes (RelPool / RelPendPool) and intent builder. The budget ARITHMETIC is
pinned in test_relational_budget; here we pin that the bridge consults + persists it correctly.
"""
from datetime import datetime, timezone

from nmem_sym import relational_budget as rb
from types import SimpleNamespace

import pytest

from nmem_sym import config as cfg
from nmem_sym import relationships as R
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import DriveAccumulator, Intent
from tests.test_bridge import make_mock_graph
from tests.test_companion_c2a import RelPool, _thread_intent
from tests.test_companion_c2b import RelPendPool


@pytest.fixture
def bridge_c3(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(cfg.settings, "concerns_enabled", True)
    monkeypatch.setattr(cfg.settings, "drives_relief_engine", True)
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    monkeypatch.setattr(R, "_table_ready", False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    assert b.effective_owner() == ""
    return b, pool


def _relates(pool):
    return [r for r in pool.pending if r["speech_act"] == "relate"]


# ── the outreach gate + on-send record ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_first_outreach_allowed_and_records_budget(bridge_c3):
    """A fresh relationship (no cost, no rhythm) always lets the first outreach through, then records
    it: presence cost rises and the contact time is stamped."""
    b, pool = bridge_c3
    await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._maybe_mint_relate(_thread_intent(summary="the interview"))
    assert len(_relates(pool)) == 1                       # first contact allowed
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.contact_cost == pytest.approx(cfg.settings.companion_contact_cost)  # cost rose by one text send
    assert rel.last_contact_at is not None                # contact time stamped for the cadence clock


@pytest.mark.asyncio
async def test_voice_modality_weights_the_presence_cost(bridge_c3, monkeypatch):
    """§4e: a voice-lane companion (companion_outreach_modality='voice') pays the higher voice presence
    cost on outreach — a spoken interjection is more intrusive than text (P3)."""
    b, pool = bridge_c3
    monkeypatch.setattr(cfg.settings, "companion_outreach_modality", "voice")
    await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._maybe_mint_relate(_thread_intent(summary="the interview"))
    assert len(_relates(pool)) == 1
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.contact_cost == pytest.approx(
        cfg.settings.companion_contact_cost * cfg.settings.companion_voice_cost_multiplier)


@pytest.mark.asyncio
async def test_second_outreach_within_cadence_is_suppressed(bridge_c3):
    """Reaching out again to the same person immediately — even about a DIFFERENT, un-deduped thread —
    is held by the cadence rhythm gate (§2.2: rhythm, not frequency)."""
    b, pool = bridge_c3
    await b._maybe_mint_relate(_thread_intent(thread_id="t_1", summary="the interview"))
    assert len(_relates(pool)) == 1
    await b._maybe_mint_relate(_thread_intent(thread_id="t_2", summary="the move"))  # distinct thread
    assert len(_relates(pool)) == 1                       # too soon → cadence gate holds it


@pytest.mark.asyncio
async def test_outreach_allowed_once_cadence_has_elapsed(bridge_c3):
    """With the cadence interval long elapsed since the last contact, a new outreach is allowed."""
    b, pool = bridge_c3
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice", last_contact_at=1000.0)
    await b._maybe_mint_relate(_thread_intent(thread_id="t_9", summary="the interview"))
    assert len(_relates(pool)) == 1                       # rhythm respected → contact lands


@pytest.mark.asyncio
async def test_low_substance_thread_is_not_pinged_even_for_fresh_person(bridge_c3):
    """§2.3 substance-over-pinging: a trivial thread (pressure below the substance bar) is remembered
    but never proactively reached out about — the one gate that applies even to a brand-new person."""
    b, pool = bridge_c3
    await R.note_thread(pool, owner_agent="", person_ref="carol", summary="a tiny aside")
    # default balanced substance threshold is 0.6; a 0.3-pressure thread is below it
    await b._maybe_mint_relate(_thread_intent(thread_id="t_sm", person_ref="carol",
                                              summary="a tiny aside", pressure=0.3))
    assert _relates(pool) == []


@pytest.mark.asyncio
async def test_presence_budget_suppresses_low_worth_outreach(bridge_c3):
    """A high accumulated presence cost drives the outreach worth below the initiative floor → hold
    (§4c: back off fast, mechanically). Isolates the worth gate (no last_contact_at → cadence skipped)."""
    b, pool = bridge_c3
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice",
                                contact_cost=1.0, contact_cost_at=datetime.now(timezone.utc))
    # modest-value thread (concern pressure 0.3): worth = 0.3 − ~1.0 < floor → suppressed
    await b._maybe_mint_relate(_thread_intent(thread_id="t_lo", summary="a small thing", pressure=0.3))
    assert _relates(pool) == []


# ── reciprocation return: reply-quality → budget + credit ─────────────────────────

@pytest.fixture
def bridge_recip(monkeypatch):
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
    return b, pool


@pytest.mark.asyncio
async def test_warm_reply_refunds_cost_and_earns_reciprocity_credit(bridge_recip):
    b, pool = bridge_recip
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice",
                                contact_cost=0.8, contact_cost_at=datetime.now(timezone.utc),
                                reciprocation_ewma=0.2)
    pool.by_id[9] = {"speech_act": "relate",
                     "substance": {"thread_id": "t_x", "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.8)   # WARM
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.contact_cost < 0.8                         # presence budget refunded
    assert rel.reciprocation_ewma > 0.2                   # give-and-take credit earned
    assert rel.last_reciprocated_at is not None           # counted as healthy reciprocation


@pytest.mark.asyncio
async def test_cold_reply_erodes_credit_without_refund(bridge_recip):
    b, pool = bridge_recip
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice",
                                contact_cost=0.8, contact_cost_at=datetime.now(timezone.utc),
                                reciprocation_ewma=0.6)
    pool.by_id[9] = {"speech_act": "relate",
                     "substance": {"thread_id": "t_x", "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.0)   # COLD (answered, score 0)
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel.reciprocation_ewma < 0.6                   # one-sided warmth erodes the credit
    assert rel.contact_cost == pytest.approx(0.8)         # ...but nothing refunded (no warmth)
    assert rel.last_reciprocated_at is None               # NOT counted as reciprocation (§4c)


# ── C3b: graceful backoff (opt-in drives_contract_social, time-in-unaddressed-state) ──────────────

@pytest.mark.asyncio
async def test_backoff_lengthens_cadence_for_unreciprocated_streak(bridge_c3, monkeypatch):
    """With the contract on, a long unreciprocated streak lengthens the cadence so an outreach the
    BASELINE rhythm would have allowed is held (§4c graceful backoff)."""
    b, pool = bridge_c3
    monkeypatch.setattr(cfg.settings, "drives_contract_social", True)
    now = datetime.now(timezone.utc).timestamp()
    B = rb.baseline_interval(cfg.settings.companion_baseline_cadence)
    # last contacted 5 baseline-periods' worth of *seconds* ago in raw terms? No — pick 1.2×B ago so
    # baseline cadence (1×B) HAS elapsed, but a long frozen streak (20×B as of last contact) pushes the
    # backed-off interval (capped 8×B) well past 1.2×B → suppressed.
    last_contact = now - 1.2 * B
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice",
                                last_contact_at=last_contact,
                                metadata={"unreciprocated_since": last_contact - 20 * B})
    await b._maybe_mint_relate(_thread_intent(thread_id="t_bk", summary="the interview"))
    assert _relates(pool) == []                            # backed off → held


@pytest.mark.asyncio
async def test_backoff_inert_when_contract_off_same_state(bridge_c3, monkeypatch):
    """The SAME long-streak state, contract OFF: only the baseline cadence applies (1×B, already
    elapsed) → the outreach lands. Proves the suppression above is the backoff, and it's opt-in."""
    b, pool = bridge_c3                                    # drives_contract_social off by default
    now = datetime.now(timezone.utc).timestamp()
    B = rb.baseline_interval(cfg.settings.companion_baseline_cadence)
    last_contact = now - 1.2 * B
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice",
                                last_contact_at=last_contact,
                                metadata={"unreciprocated_since": last_contact - 20 * B})
    await b._maybe_mint_relate(_thread_intent(thread_id="t_bk", summary="the interview"))
    assert len(_relates(pool)) == 1                        # baseline cadence elapsed → lands


@pytest.mark.asyncio
async def test_backoff_engages_with_realistic_first_contact_anchor(bridge_c3, monkeypatch):
    """Regression for the frozen-span bug: when the streak is anchored at the last contact (the
    realistic case — a person contacted once, ignored), the LIVE elapsed silence must still drive the
    backoff. Here 2×baseline has elapsed (baseline cadence would allow), but the live streak lengthens
    the interval past it → held. A frozen (last_contact − streak = 0) span would wrongly allow."""
    b, pool = bridge_c3
    monkeypatch.setattr(cfg.settings, "drives_contract_social", True)
    now = datetime.now(timezone.utc).timestamp()
    B = rb.baseline_interval(cfg.settings.companion_baseline_cadence)
    anchor = now - 2.0 * B                                 # streak_start == last_contact (first-contact anchor)
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice",
                                last_contact_at=anchor, metadata={"unreciprocated_since": anchor})
    await b._maybe_mint_relate(_thread_intent(thread_id="t_anchor", summary="the interview"))
    assert _relates(pool) == []                            # live span (2B) → interval ~2.2B > 2B → held


@pytest.mark.asyncio
async def test_streak_set_then_cleared_end_to_end(bridge_recip, monkeypatch):
    """Exercise the REAL start/clear helpers (via the RelPool metadata-UPDATE model, not monkeypatch):
    an outreach anchors the streak timestamp in metadata; a reply removes it."""
    b, pool = bridge_recip
    monkeypatch.setattr(cfg.settings, "drives_contract_social", True)
    now = datetime.now(timezone.utc).timestamp()
    B = rb.baseline_interval(cfg.settings.companion_baseline_cadence)
    # contacted 2×baseline ago, no streak yet → this outreach is allowed and anchors the streak
    await R.upsert_relationship(pool, owner_agent="", person_ref="alice", last_contact_at=now - 2.0 * B)
    await b._maybe_mint_relate(_thread_intent(thread_id="t_e2e", summary="the interview"))
    assert len(_relates(pool)) == 1
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert "unreciprocated_since" in rel.metadata          # start helper anchored it
    # a reply clears it (real clear helper, via the reply integration path)
    pool.by_id[77] = {"speech_act": "relate",
                      "substance": {"thread_id": "t_e2e", "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 77, outcome_strength=0.8)
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert "unreciprocated_since" not in rel.metadata      # clear helper removed it


@pytest.mark.asyncio
async def test_send_starts_unreciprocated_streak(bridge_c3, monkeypatch):
    b, pool = bridge_c3
    monkeypatch.setattr(cfg.settings, "drives_contract_social", True)
    seen = {}
    async def _start(_pool, **k):
        seen.update(k)
    monkeypatch.setattr(R, "start_unreciprocated_streak", _start)
    await b._maybe_mint_relate(_thread_intent(person_ref="alice"))
    assert len(_relates(pool)) == 1
    assert seen.get("person_ref") == "alice" and "at_epoch" in seen   # streak anchored on the send


@pytest.mark.asyncio
async def test_any_reply_clears_unreciprocated_streak(bridge_recip, monkeypatch):
    b, pool = bridge_recip
    monkeypatch.setattr(cfg.settings, "drives_contract_social", True)
    cleared = []
    async def _clear(_pool, **k):
        cleared.append(k.get("person_ref"))
    monkeypatch.setattr(R, "clear_unreciprocated_streak", _clear)
    pool.by_id[9] = {"speech_act": "relate", "substance": {"thread_id": "t_x", "person_ref": "alice"}}
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.8)   # warm
    await b._integrate_relate_reciprocation(pool, 9, outcome_strength=0.0)   # cold
    assert cleared == ["alice", "alice"]                  # any reply resets the streak


@pytest.mark.asyncio
async def test_streak_helpers_not_called_when_contract_off(bridge_c3, monkeypatch):
    b, pool = bridge_c3                                    # contract off
    async def _boom(*a, **k):
        raise AssertionError("streak helpers must not run when the contract is off")
    monkeypatch.setattr(R, "start_unreciprocated_streak", _boom)
    await b._maybe_mint_relate(_thread_intent(person_ref="alice"))
    assert len(_relates(pool)) == 1                        # sent, but no streak maintenance
