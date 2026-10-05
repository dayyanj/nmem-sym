"""Real-DB tests for the ConstraintLease store (nmem_sym/constraint_lease.py) — Bucket 2's
reversible wall. Proves: idempotent mint by source event (via the spine AtomicApply); a different
event refreshes; reversible (clear + expiry); resource-scoped (a denial on one scope doesn't wall
another); active_leases/lease_for read only unexpired active leases. Skips without NMEM_SYM_TEST_DSN.
Applies migrations 068 (spine_receipts — the idempotency ledger mint uses) + 069 (constraint_leases)."""
import os
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

asyncpg = pytest.importorskip("asyncpg")
pytest.importorskip("nmem.spine")

from nmem_sym import constraint_lease as cl  # noqa: E402

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres"),
    pytest.mark.asyncio,
]

_MIGDIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src", "nmem_sym", "migrations")
_T0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=timezone.utc)
_OWNER = "agent:agent_m"
_DENIAL = dict(owner=_OWNER, kind="authorization", issuer="autonomy-gate",
               operation="repo_write", resource_scope="repo:operatorj/Spwig")


@pytest_asyncio.fixture
async def pool():
    p = await asyncpg.create_pool(_DSN, min_size=2, max_size=6)
    async with p.acquire() as c:
        await c.execute("DROP TABLE IF EXISTS constraint_leases; DROP TABLE IF EXISTS spine_receipts; "
                        "DROP TABLE IF EXISTS spine_outbox")
        for mig in ("068_spine_receipts.sql", "069_constraint_leases.sql"):
            with open(os.path.join(_MIGDIR, mig)) as f:
                await c.execute(f.read())
    try:
        yield p
    finally:
        async with p.acquire() as c:
            await c.execute("DROP TABLE IF EXISTS constraint_leases; DROP TABLE IF EXISTS spine_receipts; "
                            "DROP TABLE IF EXISTS spine_outbox")
        await p.close()


async def _mint(pool, *, event_id, now=_T0, ttl=900, **over):
    kw = dict(_DENIAL); kw.update(over)
    return await cl.mint_lease(pool, source_event_id=event_id, now=now, ttl_seconds=ttl, **kw)


# ── mint + idempotency ─────────────────────────────────────────────────────────

async def test_mint_creates_scoped_active_lease(pool):
    lease = await _mint(pool, event_id="ev1")
    assert lease.state == "active" and lease.kind == "authorization"
    assert lease.operation == "repo_write" and lease.resource_scope == "repo:operatorj/Spwig"
    assert lease.active_at(_T0) and lease.expires_at == _T0 + timedelta(seconds=900)
    assert lease.applies_to("repo_write", "repo:operatorj/Spwig")
    assert not lease.applies_to("repo_write", "repo:other")      # resource-scoped


async def test_mint_idempotent_by_source_event(pool):
    a = await _mint(pool, event_id="ev1", ttl=900)
    # same event re-processed (even with a different ttl) must NOT change the lease
    b = await _mint(pool, event_id="ev1", ttl=5, now=_T0 + timedelta(minutes=1))
    assert a.constraint_id == b.constraint_id
    assert b.expires_at == a.expires_at                           # DUPLICATE: unchanged
    async with pool.acquire() as c:
        assert await c.fetchval("SELECT count(*) FROM constraint_leases") == 1


async def test_different_event_same_scope_refreshes(pool):
    await _mint(pool, event_id="ev1", ttl=900)
    later = _T0 + timedelta(minutes=10)
    b = await _mint(pool, event_id="ev2", ttl=900, now=later)      # a new denial event for the same scope
    assert b.expires_at == later + timedelta(seconds=900)          # refreshed
    async with pool.acquire() as c:
        assert await c.fetchval("SELECT count(*) FROM constraint_leases") == 1


async def test_distinct_scopes_are_distinct_leases(pool):
    await _mint(pool, event_id="ev1", resource_scope="repo:A")
    await _mint(pool, event_id="ev2", resource_scope="repo:B")
    assert len(await cl.active_leases(pool, _OWNER, now=_T0)) == 2


# ── reversibility: expiry + clear ──────────────────────────────────────────────

async def test_expiry_hides_the_lease_from_reads(pool):
    await _mint(pool, event_id="ev1", ttl=60)
    after = _T0 + timedelta(seconds=61)
    assert await cl.active_leases(pool, _OWNER, now=after) == []
    assert await cl.lease_for(pool, _OWNER, operation="repo_write",
                              resource_scope="repo:operatorj/Spwig", now=after) is None


async def test_clear_reverses_the_lease(pool):
    lease = await _mint(pool, event_id="ev1")
    cleared = await cl.clear_lease(pool, lease.constraint_id, now=_T0 + timedelta(minutes=1),
                                   authorized_at=_T0 + timedelta(minutes=1), reason="token added; authorized success")
    assert cleared is True
    assert await cl.active_leases(pool, _OWNER, now=_T0 + timedelta(minutes=2)) == []
    # clearing an already-cleared (or absent) lease is a no-op
    assert await cl.clear_lease(pool, lease.constraint_id, now=_T0 + timedelta(minutes=3),
                                authorized_at=_T0 + timedelta(minutes=3), reason="again") is False


# ── evidence-ordering fences (Codex must-fix) ──────────────────────────────────

async def test_stale_denial_does_not_shrink_a_newer_wall(pool):
    newer = await _mint(pool, event_id="evB", now=_T0 + timedelta(minutes=10), ttl=900)   # observed 12:10
    # a DELAYED older denial (observed 12:00) arrives after; must NOT overwrite the newer expiry
    await _mint(pool, event_id="evA", now=_T0, ttl=60)
    cur = await cl.get_lease(pool, newer.constraint_id)
    assert cur.expires_at == newer.expires_at and cur.source_event_id == "evB"


async def test_stale_permission_does_not_clear_a_newer_denial(pool):
    lease = await _mint(pool, event_id="evB", now=_T0 + timedelta(minutes=10))             # denial observed 12:10
    # a STALE success from 12:00 must not clear it
    assert await cl.clear_lease(pool, lease.constraint_id, now=_T0 + timedelta(minutes=11),
                                authorized_at=_T0, reason="stale success") is False
    assert await cl.active_leases(pool, _OWNER, now=_T0 + timedelta(minutes=11))            # still walled


async def test_clear_then_newer_denial_reactivates(pool):
    lease = await _mint(pool, event_id="ev1", now=_T0)
    await cl.clear_lease(pool, lease.constraint_id, now=_T0 + timedelta(minutes=5),
                         authorized_at=_T0 + timedelta(minutes=5), reason="granted")
    # a genuinely newer denial (12:20 > clear 12:05) reactivates
    re = await _mint(pool, event_id="ev2", now=_T0 + timedelta(minutes=20))
    assert re.state == "active" and re.active_at(_T0 + timedelta(minutes=21))


# ── TTL bound + owner + id-collision (Codex) ───────────────────────────────────

async def test_ttl_is_policy_bounded(pool):
    with pytest.raises(ValueError):
        await _mint(pool, event_id="ev1", ttl=cl.MAX_TTL_SECONDS + 1)      # no forever-walls
    with pytest.raises(ValueError):
        await _mint(pool, event_id="ev2", ttl=0)


async def test_owner_required(pool):
    with pytest.raises(ValueError):
        await _mint(pool, event_id="ev1", owner="")
    with pytest.raises(ValueError):
        await cl.active_leases(pool, None, now=_T0)


def test_constraint_id_is_collision_safe():
    # separator-injection must not collide (the \x1f-join bug)
    a = cl.constraint_id("o", "k", "x\x1fy", "z")
    b = cl.constraint_id("o", "k", "x", "y\x1fz")
    assert a != b


# ── reads ──────────────────────────────────────────────────────────────────────

async def test_lease_for_matches_exact_scope_only(pool):
    await _mint(pool, event_id="ev1", operation="repo_write", resource_scope="repo:A")
    assert await cl.lease_for(pool, _OWNER, operation="repo_write", resource_scope="repo:A", now=_T0) is not None
    assert await cl.lease_for(pool, _OWNER, operation="repo_write", resource_scope="repo:B", now=_T0) is None
    assert await cl.lease_for(pool, _OWNER, operation="repo_read", resource_scope="repo:A", now=_T0) is None


async def test_owner_scoping(pool):
    await _mint(pool, event_id="ev1")
    assert await cl.active_leases(pool, "agent:agent_t", now=_T0) == []     # another agent sees none


# ── validation ──────────────────────────────────────────────────────────────────

async def test_mint_rejects_unscoped_and_naive(pool):
    with pytest.raises(ValueError):
        await _mint(pool, event_id="ev1", resource_scope="")
    with pytest.raises(ValueError):
        await cl.mint_lease(pool, source_event_id="ev2", now=datetime(2026, 10, 1), ttl_seconds=60, **_DENIAL)
