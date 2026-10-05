"""Temporal expectations (Chronos Phase 3) — learning WHEN a person tends to show up, so the agent can
anticipate them ("they'll probably appear soon") and notice deviations ("this is unusual").

This is the anticipation half of the temporal organism. It learns, per (owner, person), a distribution
over the local hour-of-day: on how many distinct days has this person interacted in each hour. From
that it derives a per-hour probability p(hour) = days_with_activity(hour) / days_active, and reads the
CURRENT moment against it — the anticipatory model, where the thoughts "he'll appear soon" / "this is
unusual" arise from prediction error against a learned pattern, not a schedule.

Design mirrors ``surprise.py``: a small, standalone learner over a per-key table, folded incrementally.
The arrival SIGNAL is a real human turn (``symbol_interaction_events`` carries graph-entity engagement,
not human arrivals), recorded by the chat path via ``bridge.record_human_arrival``.

Sensing only: this surfaces anticipation into the boot-state readout. It does NOT itself send a
proactive message — that delivery decision stays with the existing pending/dispatch judge.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

log = logging.getLogger(__name__)

TEMPORAL_EXPECTATIONS_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS symbol_temporal_expectations ("
    " owner_agent text NOT NULL,"
    " counterpart_ref text NOT NULL,"           # the person, e.g. 'person:Alex'
    " buckets jsonb NOT NULL DEFAULT '{}'::jsonb,"   # {hour: {"days": int, "last_day": "YYYY-MM-DD"}}
    " days_active integer NOT NULL DEFAULT 0,"       # distinct local days with any interaction
    " last_active_day text,"                          # 'YYYY-MM-DD' of the most recent active day
    " last_seen double precision,"                    # wall epoch of the most recent interaction
    " last_absence_notice_at double precision,"       # wall epoch we last sent an absence check-in (rate-limit)
    " updated_at double precision NOT NULL DEFAULT 0,"
    " PRIMARY KEY (owner_agent, counterpart_ref))")

_MIN_DAYS_FOR_ANTICIPATION = 3    # don't anticipate on a couple of data points
_HIGH_P = 0.5                     # "usually appears in this hour" threshold
_ABSENCE_MARGIN_HOURS = 2         # how far past a usual window before "unusual" fires


async def _ensure_table(pool) -> None:
    """Lazily ensure the table AND its columns. The plain CREATE IF NOT EXISTS can't add a column to a
    table created by an earlier version, so also run the idempotent ALTER for last_absence_notice_at
    (matches the concern pressure_saved_at idiom: lazy CREATE + belt-and-braces ALTER, migration 045)."""
    await pool.execute(TEMPORAL_EXPECTATIONS_TABLE_SQL)
    await pool.execute("ALTER TABLE IF EXISTS symbol_temporal_expectations "
                       "ADD COLUMN IF NOT EXISTS last_absence_notice_at DOUBLE PRECISION")


def _tzname() -> str:
    return (os.environ.get("NMEM_LOCAL_TIMEZONE") or "").strip() or "UTC"


def _local(epoch: float) -> tuple[int, str]:
    """(local hour 0-23, local day 'YYYY-MM-DD') for a wall-epoch, in the owner's timezone."""
    dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
    tzname = _tzname()
    if tzname.upper() != "UTC":
        try:
            from zoneinfo import ZoneInfo
            dt = dt.astimezone(ZoneInfo(tzname))
        except Exception:  # noqa: BLE001 — unknown zone → UTC
            pass
    return dt.hour, dt.strftime("%Y-%m-%d")


async def record_arrival(pool, owner_agent: str, counterpart_ref: str, occurred_at: float) -> None:
    """Fold one human arrival into the (owner, person) distribution: a distinct-day increment for the
    local hour bucket (and for days_active on a new day). Idempotent within a day — many turns in the
    same hour count once. Fail-open."""
    if not counterpart_ref:
        return
    hour, day = _local(occurred_at)
    try:
        await _ensure_table(pool)
        row = await pool.fetchrow(
            "SELECT buckets, days_active, last_active_day, last_seen FROM symbol_temporal_expectations "
            "WHERE owner_agent = $1 AND counterpart_ref = $2", owner_agent, counterpart_ref)
    except Exception as e:  # noqa: BLE001
        log.debug("temporal_expectations record: setup/fetch failed: %s", e)
        return
    buckets = {}
    days_active, last_active_day, last_seen = 0, None, None
    if row is not None:
        b = row["buckets"]
        buckets = (json.loads(b) if isinstance(b, str) else b) or {}
        days_active = int(row["days_active"] or 0)
        last_active_day = row["last_active_day"]
        last_seen = row["last_seen"]
    if last_active_day != day:
        days_active += 1
        last_active_day = day
    hk = str(hour)
    bucket = buckets.get(hk) or {"days": 0, "last_day": None}
    if bucket.get("last_day") != day:
        bucket["days"] = int(bucket.get("days", 0)) + 1
        bucket["last_day"] = day
    buckets[hk] = bucket
    last_seen = max(float(last_seen or 0.0), float(occurred_at))
    now_w = datetime.now(timezone.utc).timestamp()
    try:
        await pool.execute(
            "INSERT INTO symbol_temporal_expectations"
            " (owner_agent, counterpart_ref, buckets, days_active, last_active_day, last_seen, updated_at)"
            " VALUES ($1,$2,$3::jsonb,$4,$5,$6,$7)"
            " ON CONFLICT (owner_agent, counterpart_ref) DO UPDATE SET"
            "  buckets = EXCLUDED.buckets, days_active = EXCLUDED.days_active,"
            "  last_active_day = EXCLUDED.last_active_day, last_seen = EXCLUDED.last_seen,"
            "  updated_at = EXCLUDED.updated_at",
            owner_agent, counterpart_ref, json.dumps(buckets), days_active,
            last_active_day, last_seen, now_w)
    except Exception as e:  # noqa: BLE001
        log.debug("temporal_expectations record: upsert failed: %s", e)


def _probabilities(buckets: dict, days_active: int) -> dict:
    """p(hour) = distinct-days-active-in-hour / days_active, clamped [0,1]."""
    if days_active <= 0:
        return {}
    out = {}
    for hk, b in (buckets or {}).items():
        try:
            out[int(hk)] = max(0.0, min(1.0, float((b or {}).get("days", 0)) / days_active))
        except (TypeError, ValueError):
            continue
    return out


async def top_person(pool, owner_agent: str) -> str | None:
    """The person this agent has the most temporal evidence for — the primary human whose rhythm is
    worth anticipating in the owner-scoped readout. None when there's no data."""
    try:
        await _ensure_table(pool)
        row = await pool.fetchrow(
            "SELECT counterpart_ref FROM symbol_temporal_expectations WHERE owner_agent = $1 "
            "ORDER BY days_active DESC, last_seen DESC NULLS LAST LIMIT 1", owner_agent)
    except Exception as e:  # noqa: BLE001
        log.debug("temporal_expectations top_person failed: %s", e)
        return None
    return row["counterpart_ref"] if row is not None else None


async def household_activity_level(pool, owner_agent: str, now: float | None = None) -> float | None:
    """p(now's LOCAL hour) for the agent's primary human — the "household is active right now" signal in
    [0,1], learned from real arrivals (the zeitgeber). The Phase-4b behaviour coupling uses it to be more
    exploratory during the human's usual active hours and conservative in their quiet hours. None when
    there isn't enough data. Read-only; fail-open."""
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    person = await top_person(pool, owner_agent)
    if not person:
        return None
    try:
        await _ensure_table(pool)
        row = await pool.fetchrow(
            "SELECT buckets, days_active FROM symbol_temporal_expectations "
            "WHERE owner_agent = $1 AND counterpart_ref = $2", owner_agent, person)
    except Exception as e:  # noqa: BLE001
        log.debug("household_activity_level failed: %s", e)
        return None
    if row is None:
        return None
    days_active = int(row["days_active"] or 0)
    if days_active < _MIN_DAYS_FOR_ANTICIPATION:
        return None
    b = row["buckets"]
    buckets = (json.loads(b) if isinstance(b, str) else b) or {}
    probs = _probabilities(buckets, days_active)
    return probs.get(_local(now)[0], 0.0)


async def anticipation(pool, owner_agent: str, counterpart_ref: str,
                       now: float | None = None) -> dict | None:
    """Read the CURRENT moment against a person's learned rhythm. Returns None when there isn't enough
    data (< a few active days). Otherwise a dict the readout renders:
      - name              : the bare person name
      - peak_hours        : the local hours they're usually active (p >= high)
      - last_seen_seconds : seconds since their last interaction (or None)
      - expected_soon     : bool — this/next hour is a usual window and they haven't come yet today
      - unusual_absence   : bool — a usual window has clearly passed today with no interaction
      - off_schedule      : 'early' | 'late' | None — they ARE here today but well outside a usual hour
    """
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    try:
        await _ensure_table(pool)
        row = await pool.fetchrow(
            "SELECT buckets, days_active, last_seen, last_absence_notice_at "
            "FROM symbol_temporal_expectations WHERE owner_agent = $1 AND counterpart_ref = $2",
            owner_agent, counterpart_ref)
    except Exception as e:  # noqa: BLE001
        log.debug("temporal_expectations anticipation failed: %s", e)
        return None
    if row is None:
        return None
    days_active = int(row["days_active"] or 0)
    if days_active < _MIN_DAYS_FOR_ANTICIPATION:
        return None
    b = row["buckets"]
    buckets = (json.loads(b) if isinstance(b, str) else b) or {}
    probs = _probabilities(buckets, days_active)
    if not probs:
        return None
    peak_hours = sorted(h for h, p in probs.items() if p >= _HIGH_P)
    last_seen = row["last_seen"]
    now_hour, now_day = _local(now)
    arrival_hour = None
    arrived_today = False
    if last_seen is not None:
        a_hour, a_day = _local(float(last_seen))
        arrived_today = a_day == now_day
        if arrived_today:
            arrival_hour = a_hour
    last_seen_seconds = (now - float(last_seen)) if last_seen is not None else None

    expected_soon = (not arrived_today
                     and (probs.get(now_hour, 0.0) >= _HIGH_P
                          or probs.get((now_hour + 1) % 24, 0.0) >= _HIGH_P))
    # unusual absence: a usual window earlier today has clearly passed and they haven't come
    passed_windows = [h for h in peak_hours if h + _ABSENCE_MARGIN_HOURS <= now_hour]
    unusual_absence = (not arrived_today and bool(passed_windows))
    # off-schedule presence: they DID come today, but at an ARRIVAL hour outside their usual window
    # (judge by WHEN they showed up, not the current hour — arriving on time then lingering isn't late)
    off_schedule = None
    if arrival_hour is not None and peak_hours and probs.get(arrival_hour, 0.0) < _HIGH_P:
        if arrival_hour < min(peak_hours):
            off_schedule = "early"
        elif arrival_hour > max(peak_hours):
            off_schedule = "late"
    # Rate-limit guard for the opt-in absence check-in: have we already sent one today?
    lan = row["last_absence_notice_at"]
    notified_today = lan is not None and _local(float(lan))[1] == now_day
    return {
        "name": counterpart_ref.split(":", 1)[-1],
        "counterpart_ref": counterpart_ref,
        "peak_hours": peak_hours,
        "last_seen_seconds": last_seen_seconds,
        "expected_soon": bool(expected_soon),
        "unusual_absence": bool(unusual_absence),
        "off_schedule": off_schedule,
        "usual_by_hour": (min(passed_windows) if passed_windows else (peak_hours[0] if peak_hours else None)),
        "notified_today": bool(notified_today),
    }


async def mark_absence_notice(pool, owner_agent: str, counterpart_ref: str,
                              when: float | None = None) -> None:
    """Stamp that an absence check-in was just sent (persistent once-a-day rate-limit). Fail-open."""
    when = when if when is not None else datetime.now(timezone.utc).timestamp()
    try:
        await _ensure_table(pool)
        await pool.execute(
            "UPDATE symbol_temporal_expectations SET last_absence_notice_at = $3 "
            "WHERE owner_agent = $1 AND counterpart_ref = $2", owner_agent, counterpart_ref, when)
    except Exception as e:  # noqa: BLE001
        log.debug("mark_absence_notice failed: %s", e)
