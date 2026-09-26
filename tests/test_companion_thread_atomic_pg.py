"""T083 — open_threads mutations are atomic against a REAL Postgres (not the Python fake pools).

The companion-thread suite runs against in-memory fake pools that string-match SQL; this file
validates the ACTUAL server-side JSONB statements note_thread/resolve_thread now issue, so the fake
emulation can't mask a real-SQL bug. The load-bearing case is concurrency: under the old read-
modify-write, two overlapping note_thread calls both read the same open_threads, and the second
upsert clobbered the first (a silently lost follow-up). The atomic update-element-else-append (and
the in-place status set) serialize under the row lock, so nothing is lost.
"""
import asyncio
import os

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")

from nmem_sym import config, relationships as R      # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]


@pytest_asyncio.fixture
async def pool(monkeypatch):
    monkeypatch.setattr(config.settings, "companion_mode", True)
    monkeypatch.setattr(R, "_table_ready", False)
    p = await asyncpg.create_pool(_DSN, min_size=2, max_size=8)
    await p.execute("DROP TABLE IF EXISTS symbol_relationships CASCADE")
    try:
        yield p
    finally:
        await p.execute("DROP TABLE IF EXISTS symbol_relationships CASCADE")
        await p.close()


async def _threads(pool, person_ref):
    rel = await R.get_relationship(pool, owner_agent="o", person_ref=person_ref)
    return list(rel.open_threads) if rel is not None else []


async def test_note_thread_appends_and_updates_by_id(pool):
    t1 = await R.note_thread(pool, owner_agent="o", person_ref="p1", summary="the move", salience=0.4)
    assert t1 and t1.startswith("t_")
    # Re-note the SAME summary → same id, refreshes in place (no duplicate).
    t1b = await R.note_thread(pool, owner_agent="o", person_ref="p1", summary="the move", salience=0.9)
    assert t1b == t1
    # A different summary → a distinct, appended thread.
    t2 = await R.note_thread(pool, owner_agent="o", person_ref="p1", summary="the interview")
    threads = await _threads(pool, "p1")
    assert len(threads) == 2
    moved = next(t for t in threads if t["id"] == t1)
    assert moved["salience"] == pytest.approx(0.9)          # refreshed, not duplicated
    assert {t["id"] for t in threads} == {t1, t2}


async def test_resolve_thread_sets_status_and_reports_change(pool):
    tid = await R.note_thread(pool, owner_agent="o", person_ref="p2", summary="dinner")
    assert await R.resolve_thread(pool, owner_agent="o", person_ref="p2", thread_id=tid) is True
    threads = await _threads(pool, "p2")
    assert threads[0]["status"] == "addressed"
    # Idempotent: resolving again is a no-op and reports False (no change) — the honest return.
    assert await R.resolve_thread(pool, owner_agent="o", person_ref="p2", thread_id=tid) is False
    # An unknown thread id never matches → False, no spurious write.
    assert await R.resolve_thread(pool, owner_agent="o", person_ref="p2", thread_id="nope") is False


async def test_concurrent_notes_do_not_lose_each_other(pool):
    # Seed the row so all N calls race purely on the array mutation (the exact old-RMW hazard).
    await R.note_thread(pool, owner_agent="o", person_ref="p3", summary="seed")
    results = await asyncio.gather(*[
        R.note_thread(pool, owner_agent="o", person_ref="p3", summary=f"matter {i}")
        for i in range(8)
    ])
    assert all(r is not None for r in results)
    threads = await _threads(pool, "p3")
    # seed + 8 distinct concurrent notes = 9; the old read-modify-write would drop several.
    assert len(threads) == 9
    assert len({t["id"] for t in threads}) == 9


async def test_concurrent_note_and_resolve_both_land(pool):
    seed = await R.note_thread(pool, owner_agent="o", person_ref="p4", summary="seed")
    new_summary = "late-breaking"
    note_res, resolve_res = await asyncio.gather(
        R.note_thread(pool, owner_agent="o", person_ref="p4", summary=new_summary),
        R.resolve_thread(pool, owner_agent="o", person_ref="p4", thread_id=seed),
    )
    assert note_res is not None and resolve_res is True
    threads = await _threads(pool, "p4")
    assert len(threads) == 2                                 # neither write clobbered the other
    by_id = {t["id"]: t for t in threads}
    assert by_id[seed]["status"] == "addressed"             # the resolve survived
    assert any(t["summary"] == new_summary for t in threads)  # the concurrent note survived
