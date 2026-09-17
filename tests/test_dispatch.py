"""Utterance dispatch — deliver at the opportune moment (Stages ③+④).

Proves dispatch.py from docs/design/desire-to-communicate.md: a stored utterance delivers
only to a registered, present recipient whose social-cost gate clears, via an injected
deliver callable, and is then marked delivered.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import recipients
from nmem_sym.recipients import Recipient
from nmem_sym.dispatch import dispatch_pending


@pytest.fixture(autouse=True)
def _clean():
    recipients.clear_recipients()
    yield
    recipients.clear_recipients()


class DispatchFakePool:
    """Holds pending utterance rows (mutable status) for fetch + mark-delivered."""

    def __init__(self, rows):
        self.rows = rows
        self.last_fetch_sql = ""

    async def fetch(self, sql, *args):
        self.last_fetch_sql = " ".join(sql.split())
        # mirror the real WHERE: only pending, and never a request_action (delivered via delegation)
        pend = [r for r in self.rows if r["status"] == "pending"
                and (r.get("speech_act") or "tell") != "request_action"]
        limit = args[1] if len(args) > 1 else None   # dispatch: $2 is always the LIMIT
        return pend[:limit] if limit is not None else pend

    async def execute(self, sql, *args):
        if "status = 'delivered'" in sql:
            rid = args[0]
            for r in self.rows:
                if r["id"] == rid:
                    r["status"] = "delivered"


def _row(rid=1, magnitude=0.9, relevance=1.0, addressee="dj", status="pending",
         ctx_sim=None, comms_value=None, substance=None, speech_act="tell"):
    return {"id": rid, "source": "drive:coherence", "action_type": "verify",
            "valence": "negative", "predicted": 0.9, "actual": 0.0, "delta": -0.9,
            "magnitude": magnitude, "relevance": relevance, "addressee": addressee,
            "text": "Heads-up — my verify came out worse than usual.", "status": status,
            "ctx_sim": ctx_sim, "comms_value": comms_value, "substance": substance,
            "speech_act": speech_act}


class _E:
    """Trivial embedder so dispatch computes a non-null context vector (the fake pool then
    supplies ctx_sim on rows directly — the SQL cosine is exercised live, not here)."""
    def embed(self, text):
        return [1.0, 0.0]


def _collector():
    calls = []
    async def deliver(utterance, recipient):
        calls.append((utterance, recipient))
        return True
    return deliver, calls


# ── delivery gating ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_delivers_to_present_recipient_when_worth_it():
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])          # worth = 0.9*1.0 - 0.5 = 0.4 ≥ 0
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert len(out) == 1
    assert len(calls) == 1
    assert calls[0][1].id == "dj"
    assert pool.rows[0]["status"] == "delivered"


@pytest.mark.asyncio
async def test_held_when_recipient_not_present():
    recipients.register_recipient(Recipient(id="dj", interests=["verify"]))
    # present_now defaults False
    pool = DispatchFakePool([_row()])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert out == []
    assert calls == []
    assert pool.rows[0]["status"] == "pending"   # still waiting for the right moment


@pytest.mark.asyncio
async def test_held_when_not_worth_the_interruption():
    # High interrupt cost → worth = 0.9*1.0 - 0.95 < 0 → don't cry wolf.
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.95))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert out == []
    assert pool.rows[0]["status"] == "pending"


@pytest.mark.asyncio
async def test_unknown_or_unaddressed_recipient_is_held():
    # No recipient registered for the addressee → cannot deliver.
    pool = DispatchFakePool([_row(addressee="ghost")])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert out == []
    assert pool.rows[0]["status"] == "pending"


@pytest.mark.asyncio
async def test_failed_delivery_leaves_row_pending():
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])
    async def deliver(u, r):
        return False                            # channel refused / not delivered
    out = await dispatch_pending(pool, deliver)
    assert out == []
    assert pool.rows[0]["status"] == "pending"   # retryable next moment


@pytest.mark.asyncio
async def test_deliver_exception_is_contained():
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])
    async def deliver(u, r):
        raise RuntimeError("channel down")
    out = await dispatch_pending(pool, deliver)  # must not raise
    assert out == []
    assert pool.rows[0]["status"] == "pending"


@pytest.mark.asyncio
async def test_threshold_override():
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])            # worth = 0.4
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, worth_threshold=0.6)  # raise the bar
    assert out == []                             # 0.4 < 0.6 → held


# ── opportune-recall context boost (R3) ─────────────────────────

@pytest.mark.asyncio
async def test_on_topic_boost_lifts_over_interrupt_cost(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_context_boost", 1.0)
    # Base worth = 0.9·1.0 − 0.95 = −0.05 → would be HELD on presence alone.
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.95))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(ctx_sim=0.8)])   # strongly on-topic
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, embedder=_E(), context="verify regression")
    # boosted worth = 0.9·1.0·(1 + 1.0·0.8) − 0.95 = 1.62 − 0.95 = 0.67 ≥ 0 → delivered
    assert len(out) == 1
    assert out[0]["ctx_sim"] == 0.8
    assert pool.rows[0]["status"] == "delivered"


@pytest.mark.asyncio
async def test_off_topic_no_boost_still_held(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_context_boost", 1.0)
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.95))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(ctx_sim=0.0)])   # not on-topic → boost factor 1.0
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, embedder=_E(), context="something else")
    assert out == []                               # base worth −0.05 < 0 → held
    assert pool.rows[0]["status"] == "pending"


@pytest.mark.asyncio
async def test_no_context_is_base_worth_unchanged():
    # No context/embedder → ctx_sim None → boost 1.0 → identical to pre-R3 behaviour.
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])              # ctx_sim None
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)    # worth = 0.9 − 0.5 = 0.4 → delivered
    assert len(out) == 1
    assert out[0]["ctx_sim"] is None


# ── learned comms-value factor (Phase 1 return-loop) ─────────────

@pytest.mark.asyncio
async def test_comms_value_suppresses_an_ignored_key(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_comms_value", True)
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    # base worth 0.9·1.0 − 0.5 = 0.4 (would deliver); comms_value 0.5 (this key keeps getting
    # ignored) → 0.9·1.0·0.5 − 0.5 = −0.05 → HELD.
    pool = DispatchFakePool([_row(comms_value=0.5)])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert out == []
    assert pool.rows[0]["status"] == "pending"


@pytest.mark.asyncio
async def test_comms_value_amplifies_a_landed_key(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_comms_value", True)
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.95))
    recipients.set_present("dj", True)
    # base worth 0.9 − 0.95 = −0.05 (held); comms_value 1.5 (lands well) → 1.35 − 0.95 = 0.4 → delivered.
    pool = DispatchFakePool([_row(comms_value=1.5)])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert len(out) == 1
    assert out[0]["comms_value"] == 1.5


@pytest.mark.asyncio
async def test_comms_value_neutral_with_no_history(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_comms_value", True)
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(comms_value=None)])   # no/low history → factor 1.0
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert len(out) == 1
    assert out[0]["comms_value"] == 1.0


@pytest.mark.asyncio
async def test_comms_value_flag_off_builds_no_join(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_comms_value", False)
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])
    deliver, calls = _collector()
    await dispatch_pending(pool, deliver)
    assert "symbol_outcome_expectations" not in pool.last_fetch_sql   # byte-identical off
    assert "NULL AS comms_value" in pool.last_fetch_sql


# ── compose-at-delivery (2b) ─────────────────────────────────────

def test_row_substance_parsing():
    from nmem_sym.dispatch import _row_substance
    assert _row_substance({"substance": {"actual_outcome": "x"}}) == {"actual_outcome": "x"}
    assert _row_substance({"substance": '{"actual_outcome": "x"}'}) == {"actual_outcome": "x"}
    assert _row_substance({"substance": None}) == {}
    assert _row_substance({"substance": "not json"}) == {}
    assert _row_substance({"substance": "[1,2]"}) == {}       # non-object JSON → {}


@pytest.mark.asyncio
async def test_compose_off_delivers_stored_text():
    # Flag off (default) → the mint-time candidate text is delivered verbatim (byte-identical).
    recipients.register_recipient(Recipient(id="dj", interests=["verify"], interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row()])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, llm=(["http://b"], "m"))   # llm present, flag off
    assert calls[0][0]["text"] == "Heads-up — my verify came out worse than usual."


@pytest.mark.asyncio
async def test_compose_on_delivers_composed_message(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_compose_at_delivery", True)
    seen = {}
    async def fake_render(payload, *, llm=None, substance=None, context=None, recipient_name=None):
        seen.update(substance=substance, context=context, recipient_name=recipient_name)
        return "By the way — since we're on verifies, mine just found 3 bad edges."
    monkeypatch.setattr("nmem_sym.pending.render_utterance", fake_render)
    recipients.register_recipient(Recipient(id="dj", name="DJ", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(substance={"actual_outcome": "3 bad edges"})])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, llm=(["http://b"], "m"),
                                 context="verify regression")
    assert calls[0][0]["text"] == "By the way — since we're on verifies, mine just found 3 bad edges."
    # composer received the plan + situating signals
    assert seen["substance"] == {"actual_outcome": "3 bad edges"}
    assert seen["context"] == "verify regression"
    assert seen["recipient_name"] == "DJ"


@pytest.mark.asyncio
async def test_compose_falls_back_to_stored_text_on_failure(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_compose_at_delivery", True)
    async def boom(*a, **k):
        raise RuntimeError("vLLM down")
    monkeypatch.setattr("nmem_sym.pending.render_utterance", boom)
    recipients.register_recipient(Recipient(id="dj", interests=["verify"], interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(substance={"actual_outcome": "x"})])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, llm=(["http://b"], "m"))   # compose raises
    assert len(out) == 1                                       # still delivered
    assert calls[0][0]["text"] == "Heads-up — my verify came out worse than usual."   # stored fallback


@pytest.mark.asyncio
async def test_compose_on_but_no_llm_delivers_stored_text(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_compose_at_delivery", True)
    recipients.register_recipient(Recipient(id="dj", interests=["verify"], interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(substance={"actual_outcome": "x"})])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)               # no llm → compose skipped
    assert calls[0][0]["text"] == "Heads-up — my verify came out worse than usual."


@pytest.mark.asyncio
async def test_compose_preserves_ask_shape(monkeypatch):
    """Slice 3a regression: an ASK row recomposed at delivery stays a QUESTION about the gap —
    it must NOT fall through the TELL template (a 0.0/0.0 surprise report). Real render_utterance,
    LLM phrasing off → the deterministic ASK template."""
    monkeypatch.setattr(sym_config.settings, "pending_utterance_compose_at_delivery", True)
    monkeypatch.setattr(sym_config.settings, "pending_utterance_llm_phrasing", False)
    recipients.register_recipient(Recipient(id="dj", name="DJ", interests=["verify"],
                                            interrupt_cost=0.1))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(speech_act="ask",
                                  substance={"gap": "how the billing cutover handles refunds",
                                             "curiosity_signal_id": 71})])
    deliver, calls = _collector()
    await dispatch_pending(pool, deliver, llm=(["http://b"], "m"))
    text = calls[0][0]["text"]
    assert "how the billing cutover handles refunds" in text and "?" in text
    assert "versus" not in text and "Δ" not in text          # not the TELL telemetry shape
    assert text != "Heads-up — my verify came out worse than usual."   # not the stored TELL text


# ── request_action rows are NOT on the dispatch (human) path (codex #1) ─────

@pytest.mark.asyncio
async def test_request_action_excluded_from_dispatch():
    # A request_action goes out via the delegation seam (CommsLoop), never dispatch — and it must
    # not sit in dispatch's oldest-N batch starving TELL/ASK. The query excludes it.
    recipients.register_recipient(Recipient(id="ops", interests=["x"], interrupt_cost=0.1))
    recipients.set_present("ops", True)
    pool = DispatchFakePool([_row(rid=1, addressee="ops", speech_act="request_action",
                                  substance={"task_type": "t"})])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert out == [] and calls == []                          # never delivered here
    assert "speech_act IS DISTINCT FROM 'request_action'" in pool.last_fetch_sql


# ── ASK delivery-worth (slice 3b): an ASK is a NEED, not news ─────

@pytest.mark.asyncio
async def test_ask_delivers_despite_zero_magnitude(monkeypatch):
    # A minted ASK carries magnitude=0. It must still deliver as a NEED (worth = ask_delivery_worth
    # − interrupt_cost), where a magnitude-0 TELL would be dropped.
    monkeypatch.setattr(sym_config.settings, "ask_delivery_worth", 1.0)
    recipients.register_recipient(Recipient(id="dj", interests=["ask"], interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(rid=1, magnitude=0.0, relevance=0.0, speech_act="ask",
                                  substance={"curiosity_signal_id": 71})])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert len(out) == 1                       # need 1.0 − cost 0.5 = 0.5 ≥ 0 → delivered
    assert out[0]["worth"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_zero_magnitude_tell_is_dropped():
    # Contrast: a magnitude-0 TELL has worth 0 − cost < 0 → not delivered (unchanged behaviour).
    recipients.register_recipient(Recipient(id="dj", interests=["verify"], interrupt_cost=0.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(rid=1, magnitude=0.0, relevance=1.0)])   # speech_act default tell
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert out == []


@pytest.mark.asyncio
async def test_ask_worth_reflects_substance_uncertainty(monkeypatch):
    # A more-pressing ASK (higher uncertainty) is worth more → clears a higher interrupt_cost.
    monkeypatch.setattr(sym_config.settings, "ask_delivery_worth", 1.0)
    recipients.register_recipient(Recipient(id="dj", interests=["ask"], interrupt_cost=1.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(rid=1, magnitude=0.0, speech_act="ask",
                                  substance={"uncertainty": 2.4, "curiosity_signal_id": 9})])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert len(out) == 1                       # need 2.4 − cost 1.5 = 0.9 ≥ 0
    assert out[0]["worth"] == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_ask_blocked_by_prohibitive_interrupt_cost(monkeypatch):
    # A need can still be outweighed by a very high interrupt cost (floor 1.0, no uncertainty).
    monkeypatch.setattr(sym_config.settings, "ask_delivery_worth", 1.0)
    recipients.register_recipient(Recipient(id="dj", interests=["ask"], interrupt_cost=1.5))
    recipients.set_present("dj", True)
    pool = DispatchFakePool([_row(rid=1, magnitude=0.0, speech_act="ask",
                                  substance={"curiosity_signal_id": 71})])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert out == []                           # 1.0 − 1.5 = −0.5 < 0


@pytest.mark.asyncio
async def test_only_most_relevant_present_recipient_gets_it():
    recipients.register_recipient(Recipient(id="dj", interests=["verify"],
                                            interrupt_cost=0.5))
    recipients.register_recipient(Recipient(id="ops", interests=["deploy"],
                                            interrupt_cost=0.1))
    recipients.set_present("dj", True)           # ops not present
    pool = DispatchFakePool([_row(addressee="dj")])
    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver)
    assert len(out) == 1
    assert calls[0][1].id == "dj"
