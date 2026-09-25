"""Temporal expectations (Chronos Phase 3) — learning a person's arrival rhythm + anticipation.

Mock-pool unit tests over the distinct-day distribution and the "expected soon / unusual / off-
schedule" readout. Timezone pinned to UTC so local hour == UTC hour.
"""
import json
from datetime import datetime, timezone

import pytest

import nmem_sym.temporal_expectations as te


@pytest.fixture(autouse=True)
def _utc(monkeypatch):
    monkeypatch.setenv("NMEM_LOCAL_TIMEZONE", "UTC")


def _epoch(y, m, d, h):
    return datetime(y, m, d, h, 0, 0, tzinfo=timezone.utc).timestamp()


class _Pool:
    """Stateful fake: stores rows keyed (owner, counterpart); handles the upsert + selects."""

    def __init__(self):
        self.rows: dict = {}

    async def execute(self, sql, *args):
        if "INSERT INTO symbol_temporal_expectations" in sql:
            owner, cp, buckets_json, days_active, last_active_day, last_seen, _updated = args
            self.rows[(owner, cp)] = {
                "buckets": buckets_json, "days_active": days_active,
                "last_active_day": last_active_day, "last_seen": last_seen}

    async def fetchrow(self, sql, *args):
        if "ORDER BY days_active DESC" in sql:                    # top_person
            owner = args[0]
            cands = [(k, v) for k, v in self.rows.items() if k[0] == owner]
            if not cands:
                return None
            cands.sort(key=lambda kv: (kv[1]["days_active"], kv[1].get("last_seen") or 0), reverse=True)
            return {"counterpart_ref": cands[0][0][1]}
        owner, cp = args[0], args[1]
        r = self.rows.get((owner, cp))
        if r is None:
            return None
        return {"buckets": r["buckets"], "days_active": r["days_active"],
                "last_active_day": r.get("last_active_day"), "last_seen": r.get("last_seen")}

    def seed(self, owner, cp, *, buckets, days_active, last_seen):
        self.rows[(owner, cp)] = {"buckets": json.dumps(buckets), "days_active": days_active,
                                  "last_active_day": None, "last_seen": last_seen}


@pytest.mark.asyncio
async def test_record_arrival_counts_distinct_days_per_hour():
    pool = _Pool()
    # three different days at 07:00, plus a second same-day 07:00 turn (must NOT double-count)
    for d in (20, 21, 22):
        await te.record_arrival(pool, "michelle", "person:Dayyan", _epoch(2026, 9, d, 7))
    await te.record_arrival(pool, "michelle", "person:Dayyan", _epoch(2026, 9, 22, 7) + 600)  # same day
    row = pool.rows[("michelle", "person:Dayyan")]
    buckets = json.loads(row["buckets"])
    assert row["days_active"] == 3
    assert buckets["7"]["days"] == 3            # 3 distinct days, second same-day turn ignored


@pytest.mark.asyncio
async def test_anticipation_needs_enough_days():
    pool = _Pool()
    pool.seed("michelle", "person:Dayyan", buckets={"7": {"days": 2}}, days_active=2, last_seen=None)
    assert await te.anticipation(pool, "michelle", "person:Dayyan", now=_epoch(2026, 9, 25, 6)) is None


@pytest.mark.asyncio
async def test_expected_soon_before_a_usual_window():
    pool = _Pool()
    pool.seed("michelle", "person:Dayyan", buckets={"7": {"days": 5}}, days_active=5,
              last_seen=_epoch(2026, 9, 24, 7))                      # last seen YESTERDAY
    ant = await te.anticipation(pool, "michelle", "person:Dayyan", now=_epoch(2026, 9, 25, 6, ))
    assert ant["expected_soon"] is True and ant["unusual_absence"] is False
    assert 7 in ant["peak_hours"] and ant["name"] == "Dayyan"


@pytest.mark.asyncio
async def test_unusual_absence_after_a_usual_window_passes():
    pool = _Pool()
    pool.seed("michelle", "person:Dayyan", buckets={"7": {"days": 5}}, days_active=5,
              last_seen=_epoch(2026, 9, 24, 7))                      # last seen yesterday, none today
    ant = await te.anticipation(pool, "michelle", "person:Dayyan", now=_epoch(2026, 9, 25, 11))
    assert ant["unusual_absence"] is True and ant["expected_soon"] is False
    assert ant["usual_by_hour"] == 7


@pytest.mark.asyncio
async def test_off_schedule_late_when_here_outside_usual_hour():
    pool = _Pool()
    pool.seed("michelle", "person:Dayyan", buckets={"7": {"days": 5}}, days_active=5,
              last_seen=_epoch(2026, 9, 25, 22))                     # here TODAY, but at 22:00 (late)
    ant = await te.anticipation(pool, "michelle", "person:Dayyan", now=_epoch(2026, 9, 25, 22))
    assert ant["off_schedule"] == "late" and ant["unusual_absence"] is False


@pytest.mark.asyncio
async def test_top_person_prefers_most_evidence():
    pool = _Pool()
    pool.seed("michelle", "person:Dayyan", buckets={"7": {"days": 9}}, days_active=9, last_seen=1.0)
    pool.seed("michelle", "person:Casey", buckets={"20": {"days": 2}}, days_active=2, last_seen=2.0)
    assert await te.top_person(pool, "michelle") == "person:Dayyan"
