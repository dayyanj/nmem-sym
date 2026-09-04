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

    async def fetch(self, sql, *args):
        pend = [r for r in self.rows if r["status"] == "pending"]
        limit = args[0] if args else None
        return pend[:limit] if limit is not None else pend

    async def execute(self, sql, *args):
        if "status = 'delivered'" in sql:
            rid = args[0]
            for r in self.rows:
                if r["id"] == rid:
                    r["status"] = "delivered"


def _row(rid=1, magnitude=0.9, relevance=1.0, addressee="dj", status="pending"):
    return {"id": rid, "source": "drive:coherence", "action_type": "verify",
            "valence": "negative", "predicted": 0.9, "actual": 0.0, "delta": -0.9,
            "magnitude": magnitude, "relevance": relevance, "addressee": addressee,
            "text": "Heads-up — my verify came out worse than usual.", "status": status}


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
