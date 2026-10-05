"""Bucket 2 Phase 4 slice 4.1 — the bridge lease-mint consumer (record_constraint_leases).

Runs the REAL bridge seam against a throwaway Postgres (minimal SimpleNamespace graph holding the
pool). Proves: a trusted constraint_blocked envelope → one reversible/bounded/scoped lease; idempotent
replay (no second lease); evidence-fence (a stale older denial can't shrink a live wall); a
non-blocked / 403-style / success wire mints NOTHING; the owner guard; incomplete-denial + bad-clock
skips; flag-OFF is inert (byte-identical — zero lease/receipt rows); and the seam is fail-open.
Skips unless NMEM_SYM_TEST_DSN + nmem core."""
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
pytest.importorskip("nmem.spine")
pytest.importorskip("nmem_sym.constraint_lease")

from nmem_sym import config  # noqa: E402
from nmem_sym import constraint_lease as cl  # noqa: E402
from nmem_sym.bridge import SymbolBridge  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_T0 = datetime(2026, 10, 2, 12, 0, 0, tzinfo=timezone.utc)
_OWNER = "agent_m"
_OP = "repo_write"
_SCOPE = "tool:repo_write"


def _blocked(event_id="ev1", owner=_OWNER, op=_OP, scope=_SCOPE, created_at=_T0, **over):
    w = {
        "schema_version": 1, "subject_kind": "call", "event_id": event_id, "owner_scope": owner,
        "outcome_class": "constraint_blocked", "created_at": created_at.isoformat(),
        "constraint_kind": "authorization", "constraint_issuer": "autonomy-gate",
        "constraint_operation": op, "constraint_scope": scope, "constraint_reason": "not_authorized",
    }
    w.update(over)
    return w


def _success(event_id="ok1", owner=_OWNER, created_at=_T0):
    return {"schema_version": 1, "subject_kind": "run", "event_id": event_id, "owner_scope": owner,
            "outcome_class": "success_no_deliverable", "attribution": "unknown",
            "child_class_counts": {}, "created_at": created_at.isoformat()}


async def _reset(conn):
    await conn.execute("DROP TABLE IF EXISTS constraint_leases; DROP TABLE IF EXISTS spine_receipts; "
                       "DROP TABLE IF EXISTS spine_outbox")


@pytest_asyncio.fixture
async def bridge():
    pool = await asyncpg.create_pool(_DSN, min_size=2, max_size=8)
    async with pool.acquire() as c:
        await _reset(c)
    await cl.ensure_schema(pool)                 # tables exist even for the flag-off path's row counts
    b = SymbolBridge(SimpleNamespace(pool=pool), agent_id=_OWNER)
    b._pool = pool                               # test handle
    config.settings.constraint_leases = True     # default-restored in teardown
    try:
        yield b
    finally:
        config.settings.constraint_leases = False
        async with pool.acquire() as c:
            await _reset(c)
        await pool.close()


async def _lease(bridge, op=_OP, scope=_SCOPE, now=None):
    return await cl.lease_for(bridge._pool, _OWNER, operation=op, resource_scope=scope,
                              now=now or (_T0 + timedelta(minutes=1)))


async def _lease_count(bridge):
    async with bridge._pool.acquire() as c:
        return await c.fetchval("SELECT count(*) FROM constraint_leases")


# ── mint ────────────────────────────────────────────────────────────────────────────────────────

async def test_blocked_envelope_mints_a_scoped_lease(bridge):
    out = await bridge.record_constraint_leases([_blocked()])
    assert out.get("minted") == 1
    lease = await _lease(bridge)
    assert lease is not None and lease.operation == _OP and lease.resource_scope == _SCOPE
    assert lease.owner_agent == _OWNER and lease.state == "active"
    assert lease.expires_at == _T0 + timedelta(seconds=config.settings.constraint_lease_ttl_seconds)
    # scoped: a different route is NOT walled
    assert await _lease(bridge, op="read_file", scope="tool:read_file") is None


async def test_idempotent_replay_mints_once(bridge):
    w = _blocked(event_id="dup")
    await bridge.record_constraint_leases([w])
    await bridge.record_constraint_leases([w])        # same source_event_id
    assert await _lease_count(bridge) == 1            # not inflated


async def test_stale_older_denial_does_not_shrink_a_live_wall(bridge):
    await bridge.record_constraint_leases([_blocked(event_id="new", created_at=_T0 + timedelta(hours=2))])
    live = await _lease(bridge, now=_T0 + timedelta(hours=2, minutes=1))
    # a LATER-delivered but OLDER-observed denial for the same route (different event id)
    await bridge.record_constraint_leases([_blocked(event_id="old", created_at=_T0)])
    after = await _lease(bridge, now=_T0 + timedelta(hours=2, minutes=1))
    assert after.expires_at == live.expires_at        # fence held — no shrink


# ── what must NOT mint ────────────────────────────────────────────────────────────────────────────

async def test_non_blocked_and_success_wires_mint_nothing(bridge):
    out = await bridge.record_constraint_leases([
        _success(),
        {"outcome_class": "error", "owner_scope": _OWNER, "event_id": "e", "subject_kind": "call",
         "error_subtype": "provider_fault", "created_at": _T0.isoformat()},
        "not-a-dict",
    ])
    assert await _lease_count(bridge) == 0
    assert out.get("skip_non_blocked", 0) >= 3 and "minted" not in out


async def test_owner_guard_blocks_a_foreign_envelope(bridge):
    out = await bridge.record_constraint_leases([_blocked(owner="agent:agent_t")])
    assert await _lease_count(bridge) == 0 and out.get("wrong_owner") == 1


async def test_incomplete_denial_and_bad_clock_are_skipped(bridge):
    bad = [
        _blocked(event_id="x", constraint_operation=""),          # missing operation
        _blocked(event_id="y") | {"created_at": "not-a-date"},    # unparseable clock
        _blocked(event_id="z") | {"created_at": "2026-10-02T12:00:00"},  # naive (no tz)
    ]
    out = await bridge.record_constraint_leases(bad)
    assert await _lease_count(bridge) == 0
    assert out.get("incomplete_denial") == 1 and out.get("bad_created_at") == 2


# ── flag-off byte-identical + fail-open ─────────────────────────────────────────────────────────────

async def test_flag_off_is_inert(bridge):
    config.settings.constraint_leases = False
    out = await bridge.record_constraint_leases([_blocked()])
    assert out is None and await _lease_count(bridge) == 0
    async with bridge._pool.acquire() as c:
        assert await c.fetchval("SELECT count(*) FROM spine_receipts") == 0


async def test_fail_open_on_mint_error(bridge, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("db down")
    monkeypatch.setattr("nmem_sym.constraint_lease.mint_lease", boom)
    out = await bridge.record_constraint_leases([_blocked()])   # must NOT raise
    assert out.get("mint_error") == 1 and await _lease_count(bridge) == 0
