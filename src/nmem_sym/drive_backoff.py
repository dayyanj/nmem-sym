"""Drive backoff ledger — the recall-drive contract's negative-result ledger (design §8.4 / §10.2-R4).

A ``no_match`` recall (searched, found nothing) records futility keyed by
``(owner, drive, action, target_kind, target_fingerprint)``; the producer (``seed_recall``)
and firing eligibility then SUSPEND that target until ``next_retry_at`` (exponential), instead
of re-seeding a dead query every pursuit. A target reopens when the live ``corpus_revision``
exceeds the one stored at futility time (new memory that could now match), or when a ``surfaced``
retrieval clears it.

INVARIANTS (from the design):
  * **I5 — never assert futility from a non-attempt.** ONLY ``record_no_match`` increments the
    count and extends backoff. ``unavailable`` / ``infra_fail`` / ``cancelled`` / ``abandoned`` are
    non-attempts: use ``record_non_attempt`` (admission delay on an EXISTING row only, no count
    change) or nothing.
  * **Ordering.** A ``surfaced`` clears the row; a later stale ``no_match`` can only re-create from
    count 0 (callers clear on success).
  * **Durable.** A table, not in-memory concern metadata — survives restart/eviction.

nmem-sym uses **asyncpg** directly: ``pool.fetchrow/execute/fetch`` with positional ``$1`` params.
``now`` is injectable for tests. This module is INERT until the bridge consults it behind
``NMEM_SYM_DRIVES_CONTRACT_RECALL``.
"""
from __future__ import annotations

from datetime import datetime, timezone

from nmem_sym.viz_events import viz_emit

# A NULL owner reads as "unrestricted" in the agency SQL (design §9.1); the ledger key is NOT
# NULL, so normalize an isolated/absent owner to a stable sentinel instead.
_ISOLATED_OWNER = "__isolated__"


def _norm_owner(owner: str | None) -> str:
    return (owner or "").strip() or _ISOLATED_OWNER


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(timezone.utc)


async def record_no_match(
    pool, *, owner: str | None, drive: str, action: str, target_kind: str,
    target_fingerprint: str, corpus_revision: int, base_seconds: int, cap_seconds: int,
    now: datetime | None = None,
) -> dict:
    """A REAL no_match (searched, nothing relevant): upsert, increment the count, extend backoff
    exponentially (base*2^(n-1), capped). Returns the resulting row snapshot. The ONLY path that
    accrues futility (I5). Keyed upsert → concurrent writers for one target converge on one row.
    On UPDATE, the next interval uses the PRE-increment count (= base*2^(new-1))."""
    t = _now(now)
    row = await pool.fetchrow(
        """
        INSERT INTO drive_backoff
            (owner, drive, action, target_kind, target_fingerprint, corpus_revision,
             no_result_count, first_seen, last_outcome, next_retry_at, updated_at)
        VALUES ($1, $2, $3, $4, $5, $6, 1, $7::timestamptz, 'no_match',
                $7::timestamptz + make_interval(secs => $8), $7::timestamptz)
        ON CONFLICT (owner, drive, action, target_kind, target_fingerprint) DO UPDATE SET
            no_result_count = drive_backoff.no_result_count + 1,
            corpus_revision = GREATEST(drive_backoff.corpus_revision, EXCLUDED.corpus_revision),
            last_outcome    = 'no_match',
            next_retry_at   = $7::timestamptz + make_interval(secs => LEAST(
                                  -- bound the exponent BEFORE power() so a persistently-empty
                                  -- query (no_result_count→∞) can't overflow the double before
                                  -- LEAST caps it (codex astra P2); 2^40 already dwarfs any cap.
                                  $8::double precision * power(2, LEAST(drive_backoff.no_result_count, 40)),
                                  $9::double precision)),
            updated_at      = $7::timestamptz
        RETURNING no_result_count, corpus_revision, next_retry_at
        """,
        _norm_owner(owner), drive, action, target_kind, target_fingerprint,
        int(corpus_revision), t, float(base_seconds), float(cap_seconds),
    )
    await viz_emit("drive.backoff", {"drive": drive, "reason": "no_match"})
    return dict(row) if row else {}


async def record_non_attempt(
    pool, *, owner: str | None, drive: str, action: str, target_kind: str,
    target_fingerprint: str, outcome: str, base_seconds: int, now: datetime | None = None,
) -> None:
    """A NON-attempt (unavailable/infra_fail/cancelled/abandoned): admission delay ONLY, never a
    futility increment (I5). Only delays an EXISTING row — we never mint futility state for a
    target we did not actually search; if no row exists this is a no-op."""
    t = _now(now)
    await pool.execute(
        """
        UPDATE drive_backoff SET
            last_outcome  = $6,
            next_retry_at = GREATEST(COALESCE(next_retry_at, $7::timestamptz),
                                     $7::timestamptz + make_interval(secs => $8)),
            updated_at    = $7::timestamptz
        WHERE owner = $1 AND drive = $2 AND action = $3
          AND target_kind = $4 AND target_fingerprint = $5
        """,
        _norm_owner(owner), drive, action, target_kind, target_fingerprint,
        outcome, t, float(base_seconds),
    )
    await viz_emit("drive.backoff", {"drive": drive, "reason": outcome})


async def clear(
    pool, *, owner: str | None, drive: str, action: str, target_kind: str,
    target_fingerprint: str,
) -> None:
    """A ``surfaced`` retrieval (or external reopen): the target is resolved — drop the row so it
    is immediately eligible again."""
    await pool.execute(
        """
        DELETE FROM drive_backoff
        WHERE owner = $1 AND drive = $2 AND action = $3
          AND target_kind = $4 AND target_fingerprint = $5
        """,
        _norm_owner(owner), drive, action, target_kind, target_fingerprint,
    )


async def decay(
    pool, *, owner: str | None, drive: str, action: str, target_kind: str,
    target_fingerprint: str, factor: float, floor: int = 1, now: datetime | None = None,
) -> int:
    """SOFTEN an existing futility row without deleting it (T123 v2 scout reopen): multiply
    ``no_result_count`` by ``factor`` (floored at ``floor`` so it never reaches 0 — only a real
    success clears) and make the target eligible NOW. Memory is preserved, so a wall that keeps
    coming back re-accrues from the decayed base (escalating patience). No-op / returns 0 if no row
    exists. Returns the resulting count."""
    t = _now(now)
    row = await pool.fetchrow(
        """
        UPDATE drive_backoff SET
            no_result_count = GREATEST($6::int, floor(no_result_count * $7::double precision)::int),
            next_retry_at   = $8::timestamptz,
            updated_at      = $8::timestamptz
        WHERE owner = $1 AND drive = $2 AND action = $3
          AND target_kind = $4 AND target_fingerprint = $5
        RETURNING no_result_count
        """,
        _norm_owner(owner), drive, action, target_kind, target_fingerprint,
        int(floor), float(factor), t,
    )
    return int(row["no_result_count"]) if row else 0


async def is_suspended(
    pool, *, owner: str | None, drive: str, action: str, target_kind: str,
    target_fingerprint: str, corpus_revision: int, now: datetime | None = None,
) -> bool:
    """Is this target backed off right now? True iff a row exists with ``next_retry_at`` in the
    future AND the live ``corpus_revision`` has NOT advanced past the stored one. A corpus bump
    (new evidence that could match) reopens the target regardless of the retry clock."""
    t = _now(now)
    row = await pool.fetchrow(
        """
        SELECT corpus_revision, next_retry_at FROM drive_backoff
        WHERE owner = $1 AND drive = $2 AND action = $3
          AND target_kind = $4 AND target_fingerprint = $5
        """,
        _norm_owner(owner), drive, action, target_kind, target_fingerprint,
    )
    if not row or row["next_retry_at"] is None:
        return False
    if int(corpus_revision) > int(row["corpus_revision"]):
        return False                                  # new evidence → reopened
    retry = row["next_retry_at"]
    if retry.tzinfo is None:
        retry = retry.replace(tzinfo=timezone.utc)
    return retry > t


async def active_targets(pool, *, owner: str | None, drive: str) -> set:
    """Every ``target_fingerprint`` with a ledger row for this owner+drive, REGARDLESS of retry clock.
    Unlike ``load_suspensions`` (only currently-suspended rows), this also surfaces stale/elapsed rows —
    so a caller can clear the row of a target that has RECOVERED even when no live suspension or
    in-memory concern exists (e.g. after a restart), letting a later re-occurrence start backoff fresh
    rather than inheriting the old failure exponent (codex astra)."""
    rows = await pool.fetch(
        "SELECT target_fingerprint FROM drive_backoff WHERE owner = $1 AND drive = $2",
        _norm_owner(owner), drive,
    )
    return {r["target_fingerprint"] for r in rows}


async def load_suspensions(
    pool, *, owner: str | None, drive: str, corpus_revision: int | None = None,
    now: datetime | None = None,
) -> dict:
    """The eligibility PROJECTION: ``{target_fingerprint: next_retry_at}`` for every target currently
    suspended for this owner+drive. Loaded out-of-band (design §8.4/§9.1 — the synchronous drive
    accumulator must NOT query the async ledger inside every ``aggregate()``/``top()``); the caller
    refreshes this into memory, gates the pump on the keys, and stamps each concern's
    ``suspended_until`` from the value so it is preserved-but-excluded until exactly that instant.

    Applies the SAME corpus-revision reopen predicate as ``is_suspended`` (codex astra): pass the
    live ``corpus_revision`` and a row whose stored revision is older is EXCLUDED (new evidence
    reopened it). Omit ``corpus_revision`` for the retry-clock-only view."""
    t = _now(now)
    if corpus_revision is None:
        rows = await pool.fetch(
            """
            SELECT target_fingerprint, next_retry_at FROM drive_backoff
            WHERE owner = $1 AND drive = $2
              AND next_retry_at IS NOT NULL AND next_retry_at > $3::timestamptz
            """,
            _norm_owner(owner), drive, t,
        )
    else:
        rows = await pool.fetch(
            """
            SELECT target_fingerprint, next_retry_at FROM drive_backoff
            WHERE owner = $1 AND drive = $2
              AND next_retry_at IS NOT NULL AND next_retry_at > $3::timestamptz
              AND corpus_revision >= $4
            """,
            _norm_owner(owner), drive, t, int(corpus_revision),
        )
    return {r["target_fingerprint"]: r["next_retry_at"] for r in rows}
