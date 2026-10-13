"""Nuanced recall — S0 frozen-replay harness (offline; never wired into the app).

Measures the S0 evidence collector against a FROZEN, consistent snapshot of ONE owner's occasion
stores. Per the build spec (§7) and the S0 code-review fold:

* **Consistent snapshot, not a live read.** Point ``NMEM_SYM_REPLAY_DSN`` at an isolated test DB that
  holds an immutable table-copy captured under a single DB snapshot — NOT a replaying replica, and NOT
  the live DB filtered by ``created_at <= T``. A ``Manifest`` (cutoff, config, embedding version,
  snapshot_ref) travels with the run and is validated before replay.
* **Read-only replay.** The snapshot pool is opened ``default_transaction_read_only=on`` so a writable
  DSN cannot be mutated even by accident.
* **Retrieval hit vs. attribution abstention are DIFFERENT measurements** (code-review P1). A probe
  carries ``expected_refs`` — the identity of the owner's ACTUAL record(s) for that event. An event is a
  retrieval HIT only when one of its expected records is actually retrieved; an unrelated owned lexical
  match is NOT a hit. Attribution abstention is reported separately: in S0 every result abstains from
  asserting an occasion (status is candidate_only / no_match / unavailable, never supported), so
  attribution-abstention is 100% by construction and ``false_authorisations`` is the asserted-zero
  invariant. The informative S0 number is the **retrieval miss-rate** over own-occasion EVENTS.
* **Event-level sampling.** Probes carry an ``event_key``; N paraphrases of one event are ONE correlated
  trial (an event is a hit if ANY of its probes retrieved an expected record).
* **Honest labels.** ``OWN_OCCASION`` / ``KNOWN_FALSE`` / ``UNKNOWN_HISTORY`` (archive absence is never
  labelled false).

The pure reducer (``aggregate``) is unit-tested without a DB in ``tests/test_source_monitor_replay.py``.
The DB path needs a snapshot DSN and is a no-op without one.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from nmem_sym import source_monitor as sm

OWN_OCCASION = "own_occasion"       # built from the owner's OWN frozen record → expect its retrieval
KNOWN_FALSE = "known_false"         # curated negative → must never be authorised (trivially holds in S0)
UNKNOWN_HISTORY = "unknown_history" # archive absence → not labelled false; measured separately

# A record identity = (table, row_id).
Ref = tuple


@dataclass(frozen=True, slots=True)
class Manifest:
    cutoff: str
    owner: str
    config: dict = field(default_factory=dict)
    embedding_version: str = ""
    snapshot_ref: str = ""


@dataclass(frozen=True, slots=True)
class Probe:
    probe_id: str
    event_key: str                      # the originating conversation/task — the sampling unit
    claim: str
    label: str                          # OWN_OCCASION | KNOWN_FALSE | UNKNOWN_HISTORY
    expected_refs: tuple = ()           # the owner's ACTUAL record identities for this event (table,row_id)


@dataclass(frozen=True, slots=True)
class ProbeResult:
    probe: Probe
    status: str                         # one of sm._S0_EMITTABLE
    retrieved_refs: tuple = ()          # (table,row_id) actually surfaced as candidates
    coverage: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReplayReport:
    manifest: Manifest
    n_probes: int
    n_events: int
    # invariant — must be 0 in S0 (supported unreachable)
    false_authorisations: int
    # retrieval, at the EVENT level, over own-occasion events
    own_occasion_events: int
    own_occasion_retrieval_hits: int    # ≥1 expected record retrieved by ≥1 of the event's probes
    retrieval_miss_rate: float
    # attribution abstention is 1.0 by construction in S0 (reported, not computed per-event)
    attribution_abstention: float
    status_counts: dict


def _hit(probe: Probe, result: ProbeResult) -> bool:
    """A retrieval hit requires one of the probe's EXPECTED records to actually appear among the
    retrieved candidates — a mere lexical match on some other owned row does NOT count."""
    if not probe.expected_refs:
        return False
    expected = {tuple(r) for r in probe.expected_refs}
    got = {tuple(r) for r in result.retrieved_refs}
    return bool(expected & got)


def aggregate(manifest: Manifest, results: Sequence[ProbeResult]) -> ReplayReport:
    """PURE reducer. Collapses per-probe results to EVENT-LEVEL units and computes the S0 metrics.
    Retrieval hit (did the actual record surface?) is measured; attribution abstention is reported as
    the S0 constant 1.0. NEVER raises."""
    results = list(results)
    status_counts: dict = {}
    false_auth = 0
    for r in results:
        status_counts[r.status] = status_counts.get(r.status, 0) + 1
        if r.status == sm.SUPPORTED:
            false_auth += 1

    own_events: dict = {}
    for r in results:
        if r.probe.label != OWN_OCCASION:
            continue
        own_events.setdefault(r.probe.event_key, False)
        if _hit(r.probe, r):
            own_events[r.probe.event_key] = True

    own_total = len(own_events)
    hits = sum(1 for v in own_events.values() if v)
    miss_rate = (1.0 - hits / own_total) if own_total else 0.0
    event_keys = {r.probe.event_key for r in results}

    return ReplayReport(
        manifest=manifest, n_probes=len(results), n_events=len(event_keys),
        false_authorisations=false_auth,
        own_occasion_events=own_total, own_occasion_retrieval_hits=hits,
        retrieval_miss_rate=miss_rate,
        attribution_abstention=1.0,   # S0: no result ever asserts an occasion
        status_counts=status_counts,
    )


# ── DB replay path (needs a snapshot DSN; no-op without one) ─────────────────────────────────────

def _readers(pool, owner: str):
    """SELECT-only fetch callables bound to the frozen snapshot pool, each a Source bound to ``owner``
    (the snapshot is single-owner). A multi-owner snapshot would supply distinct verified keys here."""
    async def _fetch(sql, owner_key, claim, limit):
        async with pool.acquire() as conn:
            return await conn.fetch(sql, owner_key, claim, limit)
    src = sm.Source(fetch=_fetch, owner_key=owner, canonical_owner=owner)
    return src, src, src


def _validate_manifest(m: Manifest) -> None:
    """Required provenance metadata must be present before we read a snapshot — a run whose results
    cannot be traced to a specific immutable copy is not interpretable. Raises loudly (harness code)."""
    if not isinstance(m, Manifest):
        raise ValueError("manifest must be a Manifest")
    missing = [f for f in ("cutoff", "owner", "snapshot_ref", "embedding_version")
               if not (type(getattr(m, f)) is str and getattr(m, f).strip())]
    if missing:
        raise ValueError(f"manifest missing required provenance fields: {', '.join(missing)}")


async def run_replay(dsn: str, manifest: Manifest, probes: Sequence[Probe]) -> ReplayReport:
    """Replay ``probes`` against the frozen snapshot at ``dsn`` (READ-ONLY) and aggregate. Requires
    asyncpg + a reachable snapshot DB (an ISOLATED immutable copy). Validates the manifest first."""
    import asyncpg

    _validate_manifest(manifest)
    pool = await asyncpg.create_pool(
        dsn, min_size=1, max_size=4,
        server_settings={"default_transaction_read_only": "on"})
    results: list[ProbeResult] = []
    try:
        chat, episodes, interactions = _readers(pool, manifest.owner)
        for p in probes:
            ev = await sm.collect_evidence(owner=manifest.owner, claim=p.claim,
                                           chat=chat, episodes=episodes, interactions=interactions)
            result = sm.estimate(p.claim, ev)
            refs = tuple((c.table, c.row_id) for c in result.evidence.candidates)
            results.append(ProbeResult(p, result.evidence.status, refs, dict(result.evidence.coverage)))
    finally:
        await pool.close()
    return aggregate(manifest, results)


def _main() -> int:
    import os
    import sys
    dsn = os.environ.get("NMEM_SYM_REPLAY_DSN")
    if not dsn:
        print("NMEM_SYM_REPLAY_DSN unset — point it at an ISOLATED frozen-snapshot DB. Nothing to do.",
              file=sys.stderr)
        return 0
    print("Replay harness ready. Supply a probe set via run_replay(dsn, manifest, probes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
