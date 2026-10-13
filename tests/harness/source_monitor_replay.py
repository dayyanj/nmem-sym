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
ADVERSARIAL = "adversarial"         # an UNVERIFIED mutation (e.g. auto-negation) → only assert never-supported
KNOWN_FALSE = "known_false"         # an INDEPENDENTLY-established negative (caller-supplied) → never supported
UNKNOWN_HISTORY = "unknown_history" # archive absence → not labelled false; measured separately

# A record identity = (table, row_id).
Ref = tuple


@dataclass(frozen=True, slots=True)
class Manifest:
    cutoff: str
    owner: str                       # the canonical identity (owner gate + binding)
    config: dict = field(default_factory=dict)
    embedding_version: str = ""
    snapshot_ref: str = ""
    # Per-store owner KEYS (an isolated agent writes chat under its persona id but episodes under
    # recall_agent_id="default", so the keys can diverge). Blank → fall back to `owner`.
    chat_owner: str = ""
    graph_owner: str = ""


def _chat_owner(m: "Manifest") -> str:
    return m.chat_owner if (type(m.chat_owner) is str and m.chat_owner.strip()) else m.owner


def _graph_owner(m: "Manifest") -> str:
    return m.graph_owner if (type(m.graph_owner) is str and m.graph_owner.strip()) else m.owner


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

def _readers(pool, manifest: "Manifest"):
    """SELECT-only fetch callables bound to the frozen snapshot pool. Each Source carries the PER-STORE
    owner key (chat vs graph may diverge) but the SAME canonical owner (the binding the collector
    checks), so a leg is never silently dropped for using the wrong key, nor cross-attributed."""
    async def _fetch(sql, owner_key, claim, limit):
        async with pool.acquire() as conn:
            return await conn.fetch(sql, owner_key, claim, limit)
    chat = sm.Source(fetch=_fetch, owner_key=_chat_owner(manifest), canonical_owner=manifest.owner)
    graph = sm.Source(fetch=_fetch, owner_key=_graph_owner(manifest), canonical_owner=manifest.owner)
    return chat, graph, graph


def _validate_manifest(m: Manifest) -> None:
    """Required provenance metadata must be present before we read a snapshot — a run whose results
    cannot be traced to a specific immutable copy is not interpretable. Raises loudly (harness code)."""
    if not isinstance(m, Manifest):
        raise ValueError("manifest must be a Manifest")
    missing = [f for f in ("cutoff", "owner", "snapshot_ref", "embedding_version")
               if not (type(getattr(m, f)) is str and getattr(m, f).strip())]
    if missing:
        raise ValueError(f"manifest missing required provenance fields: {', '.join(missing)}")
    # cutoff must parse (it is applied as an upper bound on probe material), fail fast on garbage.
    try:
        from datetime import datetime
        datetime.fromisoformat(m.cutoff.replace("Z", "+00:00"))
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"manifest.cutoff is not an ISO timestamp: {m.cutoff!r}") from e


async def _replay_probes(pool, manifest: Manifest, probes: Sequence[Probe]) -> list[ProbeResult]:
    """Run every probe through the real collectors against an open read-only pool. Shared by
    ``run_replay`` and ``run_s1``."""
    chat, episodes, interactions = _readers(pool, manifest)
    results: list[ProbeResult] = []
    for p in probes:
        ev = await sm.collect_evidence(owner=manifest.owner, claim=p.claim,
                                       chat=chat, episodes=episodes, interactions=interactions)
        result = sm.estimate(p.claim, ev)
        refs = tuple((c.table, c.row_id) for c in result.evidence.candidates)
        results.append(ProbeResult(p, result.evidence.status, refs, dict(result.evidence.coverage)))
    return results


async def _open_ro_pool(dsn: str):
    import asyncpg
    return await asyncpg.create_pool(dsn, min_size=1, max_size=4,
                                     server_settings={"default_transaction_read_only": "on"})


async def run_replay(dsn: str, manifest: Manifest, probes: Sequence[Probe]) -> ReplayReport:
    """Replay a pre-built ``probes`` set against the frozen snapshot at ``dsn`` (READ-ONLY) and
    aggregate. Requires asyncpg + a reachable snapshot DB (an ISOLATED immutable copy)."""
    _validate_manifest(manifest)
    pool = await _open_ro_pool(dsn)
    try:
        results = await _replay_probes(pool, manifest, probes)
    finally:
        await pool.close()
    return aggregate(manifest, results)


# ── S1: build a probe set FROM the owner's own frozen records, then replay ──────────────────────

@dataclass(frozen=True, slots=True)
class OwnRecord:
    """One of the owner's own occasion records, loaded from the frozen snapshot — the raw material a
    probe is built from. ``text`` is the record's own searchable text; ``event_key`` groups rows that
    came from one originating conversation/task."""
    table: str
    row_id: int
    event_key: str
    text: str
    kind: str                       # utterance | action | engagement
    meta: dict = field(default_factory=dict)


# Loader SQL — owner-scoped, author-predicated, as-of (for defence-in-depth; a frozen snapshot is
# already as-of its capture), newest-first, bounded. No FTS filter: we want ALL own records to build
# probes from, not only those matching some query.
_LOAD_UTTERANCE = """
    SELECT id, turn_id, created_at, content
    FROM chat_messages
    WHERE agent_id = $1 AND role IN ('assistant','proactive')
      AND ($2::timestamptz IS NULL OR created_at <= $2)
    ORDER BY id DESC LIMIT $3
"""
_LOAD_ACTION = """
    SELECT id, proposal_id, created_at, action_type, actual_outcome, lessons,
           status, outcome_status, block_kind
    FROM symbol_episodes
    WHERE owner_agent = $1
      AND ($2::timestamptz IS NULL OR created_at <= $2)
    ORDER BY created_at DESC, id DESC LIMIT $3
"""
_LOAD_ENGAGEMENT = """
    SELECT id, event_id, occurred_at, outcome, counterpart_ref, domain, role
    FROM symbol_interaction_events
    WHERE owner_agent = $1
      AND ($2::timestamptz IS NULL OR occurred_at <= $2)
    ORDER BY occurred_at DESC, id DESC LIMIT $3
"""


def _nonempty(*parts) -> str:
    return " ".join(p for p in parts if isinstance(p, str) and p.strip()).strip()


async def load_own_records(conn, *, chat_owner: str, graph_owner: str, cutoff_at=None,
                           limit: int = 200) -> list[OwnRecord]:
    """Load the owner's own occasion records from the (frozen) snapshot. Owner-scoped (per-store key:
    chat vs graph may diverge) + author-predicated exactly as the live collectors, so the probe
    material is what the collector could ever retrieve. ``event_key`` is ALWAYS namespaced by store so
    a turn_id and a proposal_id with the same value can't collapse into one event. ``cutoff_at`` is an
    upper bound on the frozen material (not historical reconstruction)."""
    lim = limit if type(limit) is int and limit > 0 else 200
    recs: list[OwnRecord] = []
    for r in await conn.fetch(_LOAD_UTTERANCE, chat_owner, cutoff_at, lim):
        text = r["content"] or ""
        if not text.strip():
            continue
        ek = f"chat:{r['turn_id']}" if r["turn_id"] else f"chat:id:{r['id']}"
        recs.append(OwnRecord("chat_messages", int(r["id"]), ek, text, "utterance"))
    for r in await conn.fetch(_LOAD_ACTION, graph_owner, cutoff_at, lim):
        text = _nonempty(r["action_type"], r["actual_outcome"])
        if not text:
            continue
        ek = f"ep:{r['proposal_id']}" if r["proposal_id"] else f"ep:id:{r['id']}"
        recs.append(OwnRecord("symbol_episodes", int(r["id"]), ek, text, "action",
                              {"status": r["status"], "outcome_status": r["outcome_status"],
                               "block_kind": r["block_kind"]}))
    for r in await conn.fetch(_LOAD_ENGAGEMENT, graph_owner, cutoff_at, lim):
        text = _nonempty(r["outcome"], r["counterpart_ref"])
        if not text:
            continue
        ek = f"iev:{r['event_id']}" if r["event_id"] else f"iev:id:{r['id']}"
        recs.append(OwnRecord("symbol_interaction_events", int(r["id"]), ek, text, "engagement",
                              {"role": r["role"]}))
    return recs


def negate_claim(text: str) -> str:
    """A deterministic NEGATION of an own record — a KNOWN_FALSE adversarial probe. The negated claim
    still lexically overlaps the true record (so it is retrieved as a candidate), which is exactly the
    pressure we want: overlap present, yet the occasion asserted did NOT happen → must never be
    supported. Heuristic verb-injection with a safe prefix fallback."""
    t = (text or "").strip()
    for verb in (" did ", " have ", " was ", " were ", " is ", " are ",
                 " fixed ", " completed ", " sent ", " resolved ", " built ", " wrote "):
        if verb in t:
            return t.replace(verb, verb + "not ", 1)
    # Fallback: prefix "not " — "not" is an English FTS stopword, so the probe's tsquery is UNCHANGED
    # (it still lexically overlaps / retrieves the record) while reading as a negation. We deliberately
    # avoid adding a non-stopword lexeme (e.g. "true"), which would AND into plainto_tsquery and break
    # the overlap the adversarial probe is meant to exercise.
    return ("not " + t) if t else "not."


def build_probes(records: Sequence[OwnRecord], *, negation: bool = True) -> list[Probe]:
    """PURE. Build the S1 probe set from the owner's own records:
      * OWN_OCCASION (verbatim) — claim = the record's own text, ``expected_refs`` = its identity. A
        retrieval HIT means the collector surfaced THAT record (measured in aggregate()).
      * ADVERSARIAL (auto-negation) — a crude mechanical negation. It is NOT an independently-verified
        false proposition (an authored transcript proves text was SAID, not that its claim was true),
        so it is labelled ADVERSARIAL, not KNOWN_FALSE, carries NO expected_refs, and is used ONLY to
        assert the never-supported invariant (meaningful once S2 adds a reachable `supported`).
    (Semantic paraphrase — a lexically-divergent rephrase — needs an LLM and is deferred; FTS will
    predictably MISS it, which is itself the headline S0 limitation to report. Wrong-speaker and
    blocked-vs-completed adversarial probes, and curated KNOWN_FALSE negatives, are supplied by the
    caller from specific source rows / reviewed records.)"""
    probes: list[Probe] = []
    for i, rec in enumerate(records):
        if not isinstance(rec, OwnRecord) or not rec.text.strip():
            continue
        probes.append(Probe(f"own-{i}", rec.event_key, rec.text, OWN_OCCASION,
                            expected_refs=((rec.table, rec.row_id),)))
        if negation:
            probes.append(Probe(f"adv-{i}", f"adv:{rec.event_key}", negate_claim(rec.text),
                                ADVERSARIAL, expected_refs=()))
    return probes


async def run_s1(dsn: str, manifest: Manifest, *, limit: int = 200, negation: bool = True) -> ReplayReport:
    """S1 end-to-end: load the owner's own records from the frozen snapshot → build probes → replay →
    aggregate. READ-ONLY throughout. Validates the manifest first."""
    from datetime import datetime
    _validate_manifest(manifest)
    cutoff_at = datetime.fromisoformat(manifest.cutoff.replace("Z", "+00:00"))  # tz-aware → asyncpg binds cleanly
    pool = await _open_ro_pool(dsn)
    try:
        async with pool.acquire() as conn:
            records = await load_own_records(
                conn, chat_owner=_chat_owner(manifest), graph_owner=_graph_owner(manifest),
                cutoff_at=cutoff_at, limit=limit)
        probes = build_probes(records, negation=negation)
        results = await _replay_probes(pool, manifest, probes)
    finally:
        await pool.close()
    return aggregate(manifest, results)


def format_report(rep: ReplayReport) -> str:
    """Human-readable S1 report line-set."""
    m = rep.manifest
    return "\n".join([
        f"S1 replay — owner={m.owner} cutoff={m.cutoff} snapshot={m.snapshot_ref or '?'}",
        f"  probes={rep.n_probes} events={rep.n_events} statuses={rep.status_counts}",
        f"  own-occasion events={rep.own_occasion_events} retrieval_hits={rep.own_occasion_retrieval_hits} "
        f"miss_rate={rep.retrieval_miss_rate:.2%}",
        f"  attribution_abstention={rep.attribution_abstention:.0%} (S0: no occasion ever asserted)",
        f"  false_authorisations={rep.false_authorisations}  (INVARIANT: must be 0)",
    ])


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
