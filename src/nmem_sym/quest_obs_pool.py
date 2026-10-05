"""Dedicated, bounded connection pool for the SHADOW quest observatories (K0a capture + K0b would-decide).

Both observatories write fire-and-forget rows to the agent's Postgres. Borrowing the PRODUCER's pool for
those writes lets a slow/locked observation INSERT hold a connection a producer needs (codex P1). This
module hands them a SEPARATE pool so observations NEVER contend with producers for a connection — and if
that dedicated pool can't be provisioned or is saturated, the observation is dropped (counted by the
caller), never falling back to the producer pool.

DSN: taken from the PRODUCER pool passed by the caller (``pool._connect_args[0]`` — asyncpg stores the
create_pool DSN there; the live host passes the DSN explicitly to the graph pool and does NOT set
``NMEM_SYM_DB_DSN``, so ``config.settings.db_dsn`` is only a last-resort fallback). Extracted once, cached.

Sizing / footprint: ``min_size=0`` ⇒ no connections are opened until the first observation. ``max_size`` =
K0a's in-flight budget (2) + K0b's (1) = 3, so concurrent observers never wait on each other under normal
load. A released connection is NOT instantly closed — asyncpg keeps it for ``max_inactive_connection_lifetime``
(we set 30s, vs asyncpg's 300s default), so after a burst the pool holds up to 3 idle server connections,
shrinking to 0 within ~30s of the last observation. So the observer family's steady-state DB footprint is 0
connections and its peak is 3 — the explicit, bounded price of never blocking a producer on a
connection-constrained server (it removes LOCAL pool contention; the 3 extra SERVER slots are accounted for
here). Not explicitly closed — it lives for the process; connections are reclaimed on idle-expiry / exit.
"""
from __future__ import annotations

import asyncio
import logging

from . import config

log = logging.getLogger(__name__)

_OBS_POOL_MIN = 0
_OBS_POOL_MAX = 3           # K0a _MAX_INFLIGHT (2) + K0b _MAX_INFLIGHT (1)
_OBS_POOL_IDLE_S = 30.0     # close idle observer conns after 30s (vs asyncpg's 300s default) → ~0 steady-state

_pool = None
_lock = asyncio.Lock()
_failed = False             # once creation fails (no DSN / connect error) stop retrying this process


def _extract_dsn(producer_pool) -> str | None:
    """Best-effort DSN of an asyncpg pool: the positional dsn create_pool was given, else a ``dsn`` kwarg,
    else ``config.settings.db_dsn``, else None. Pure + guarded — never raises."""
    try:
        args = getattr(producer_pool, "_connect_args", None)
        if args and isinstance(args[0], str) and args[0]:
            return args[0]
    except Exception:  # noqa: BLE001 — private-attr shape drift must not break observation
        pass
    try:
        kw = getattr(producer_pool, "_connect_kwargs", None) or {}
        dsn = kw.get("dsn")
        if isinstance(dsn, str) and dsn:
            return dsn
    except Exception:  # noqa: BLE001
        pass
    return getattr(config.settings, "db_dsn", None)


async def get_observer_pool(producer_pool):
    """The dedicated observer pool (lazily created from the producer pool's DSN, cached), or None if the
    DSN can't be determined / creation failed → the caller DROPS the observation (never uses producer_pool
    for the write). Never raises."""
    global _pool, _failed
    if _pool is not None:
        return _pool
    if _failed:
        return None
    async with _lock:
        if _pool is not None:
            return _pool
        if _failed:
            return None
        dsn = _extract_dsn(producer_pool)
        if not dsn:
            # Do NOT latch _failed (codex P2): a DSN-less producer pool here must not permanently dark-out a
            # LATER caller that supplies a DSN-bearing pool. Extraction is cheap + does no I/O, so just drop
            # this one observation and retry on the next. (Only a real CREATION failure below is sticky.)
            log.debug("quest observer pool: no DSN resolvable from this producer pool/config → drop (retry next)")
            return None
        try:
            import asyncpg
            _pool = await asyncpg.create_pool(
                dsn, min_size=_OBS_POOL_MIN, max_size=_OBS_POOL_MAX,
                max_inactive_connection_lifetime=_OBS_POOL_IDLE_S)
        except Exception as e:  # noqa: BLE001 — a failed dedicated pool must not surface or fall back
            _failed = True      # a real connect failure IS sticky — don't retry-storm a down DB
            log.debug("quest observer pool: create failed (observations will drop): %s", e)
            return None
        log.info("quest observer pool: dedicated pool up (min=%d max=%d) — observations isolated from "
                 "producer pool", _OBS_POOL_MIN, _OBS_POOL_MAX)
        return _pool


async def _reset_for_test() -> None:  # pragma: no cover — test helper
    """Close + clear the cached pool so a test can re-provision it."""
    global _pool, _failed
    if _pool is not None:
        try:
            await _pool.close()
        except Exception:  # noqa: BLE001
            pass
    _pool = None
    _failed = False
