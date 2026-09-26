"""T084 — dispatch presence fairness against a REAL Postgres (not the fake pool).

The old dispatch fetched the oldest LIMIT pending rows BEFORE checking recipient presence, so a
prefix of oldest rows addressed to ABSENT recipients filled the batch and the per-row present_now
check discarded the whole prefix — starving a deliverable row addressed to a PRESENT recipient
behind them (it was never fetched). The fix filters the batch to present-addressed rows IN THE
QUERY (`p.addressee = ANY($n::text[])`), before the LIMIT. This exercises that actual SQL.
"""
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import recipients                          # noqa: E402
from nmem_sym.recipients import Recipient                # noqa: E402
from nmem_sym.dispatch import dispatch_pending           # noqa: E402
from nmem_sym.pending import PENDING_UTTERANCES_TABLE_SQL  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=1, max_size=3)
    await p.execute("DROP TABLE IF EXISTS symbol_pending_utterances CASCADE")
    await p.execute(PENDING_UTTERANCES_TABLE_SQL)
    recipients.clear_recipients()
    try:
        yield p
    finally:
        recipients.clear_recipients()
        await p.execute("DROP TABLE IF EXISTS symbol_pending_utterances CASCADE")
        await p.close()


async def _insert(pool, addressee, age_seconds):
    # magnitude·relevance = 1 so worth clears a 0 threshold with interrupt_cost 0.
    await pool.execute(
        "INSERT INTO symbol_pending_utterances "
        "(addressee, magnitude, relevance, text, status, speech_act, created_at) "
        "VALUES ($1, 1.0, 1.0, $2, 'pending', 'tell', NOW() - make_interval(secs => $3))",
        addressee, f"note for {addressee}", float(age_seconds),
    )


def _collector():
    calls = []
    async def deliver(utterance, recipient):
        calls.append((utterance, recipient))
        return True
    return deliver, calls


async def test_absent_prefix_does_not_starve_present_recipient(pool):
    # Three recipients; only 'here' is reachable now.
    for rid in ("gone_a", "gone_b", "here"):
        recipients.register_recipient(Recipient(id=rid, interests=["x"], interrupt_cost=0.0))
    recipients.set_present("gone_a", False)
    recipients.set_present("gone_b", False)
    recipients.set_present("here", True)
    # FIFO order: the two absent-addressed rows are OLDEST, the deliverable one is newest.
    await _insert(pool, "gone_a", age_seconds=30)
    await _insert(pool, "gone_b", age_seconds=20)
    await _insert(pool, "here", age_seconds=10)

    deliver, calls = _collector()
    # limit=2: pre-fix this fetched [gone_a, gone_b] and delivered NOTHING (both discarded post-fetch),
    # starving 'here'. Post-fix the query drops the absent rows before the LIMIT, so 'here' is fetched.
    out = await dispatch_pending(pool, deliver, limit=2, worth_threshold=0.0)

    assert len(calls) == 1
    assert calls[0][1].id == "here"
    assert len(out) == 1
    delivered = await pool.fetchval(
        "SELECT status FROM symbol_pending_utterances WHERE addressee = 'here'")
    assert delivered == "delivered"
    # The absent rows are untouched (still pending) — not lost, just not deliverable this cycle.
    still_pending = await pool.fetchval(
        "SELECT count(*) FROM symbol_pending_utterances WHERE status = 'pending'")
    assert still_pending == 2


async def test_no_one_present_delivers_nothing_without_error(pool):
    recipients.register_recipient(Recipient(id="gone", interests=["x"], interrupt_cost=0.0))
    recipients.set_present("gone", False)
    await _insert(pool, "gone", age_seconds=10)

    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, worth_threshold=0.0)  # empty present set → ANY('{}')

    assert calls == []
    assert out == []
    still_pending = await pool.fetchval(
        "SELECT count(*) FROM symbol_pending_utterances WHERE status = 'pending'")
    assert still_pending == 1


async def test_specific_addressee_path_unaffected(pool):
    # When a specific addressee IS requested, the present-set filter does not apply (addr_clause
    # scopes the batch); delivery still gates on present_now per-row.
    recipients.register_recipient(Recipient(id="dj", interests=["x"], interrupt_cost=0.0))
    recipients.set_present("dj", True)
    await _insert(pool, "dj", age_seconds=10)

    deliver, calls = _collector()
    out = await dispatch_pending(pool, deliver, addressee="dj", worth_threshold=0.0)

    assert len(calls) == 1 and calls[0][1].id == "dj"
    assert len(out) == 1
