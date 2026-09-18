"""Companion follow-up-thread PRODUCER — projects nmem memory's open commitments into open_threads.

The missing WRITER of `open_threads` (`bridge._sync_relational_threads_from_commitments`), mirroring
the pull+mirror+reconcile shape of `_sync_curiosity_concerns`: pull `mem.commitments.list("open")`,
note each as a `commit:<id>` thread on the requester's Relationship, and reconcile threads whose
commitment has closed. Requesters use `person:<id>` (the realistic voice-resolved key, which
canonical_person_ref returns unchanged — bare-name canonicalisation is covered in test_companion_person_key).
"""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from nmem_sym import config as cfg
from nmem_sym import relationships as R
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph
from tests.test_companion_c2a import RelPool


def _commit(cid, requester, description, importance=1.0, deadline=None, status="open"):
    return SimpleNamespace(id=cid, requester=requester, description=description,
                           importance=importance, deadline=deadline, status=status)


class _FakeCommitments:
    def __init__(self, items):
        self.items = list(items)

    async def list(self, status="open"):
        return [c for c in self.items if c.status == status]


@pytest.fixture
def bridge_prod(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(cfg.settings, "companion_thread_sync_interval", 0.0)  # every call runs
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    monkeypatch.setattr(R, "_table_ready", False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    return b, pool


def _mem(items):
    return SimpleNamespace(commitments=_FakeCommitments(items))


async def _threads(pool, person):
    rel = await R.get_relationship(pool, owner_agent="", person_ref=person)
    return rel.open_threads if rel is not None else []


# ── projection ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_projects_open_commitment_to_thread(bridge_prod):
    b, pool = bridge_prod
    b._memory = _mem([_commit(7, "person:alice", "send the quarterly report", importance=0.8)])
    await b._sync_relational_threads_from_commitments()
    threads = await _threads(pool, "person:alice")
    assert len(threads) == 1
    t = threads[0]
    assert t["id"] == "commit:7"
    assert t["summary"] == "send the quarterly report"
    assert t["salience"] == pytest.approx(0.8)
    assert t["status"] == "open"


@pytest.mark.asyncio
async def test_due_at_mapped_from_deadline(bridge_prod):
    b, pool = bridge_prod
    dl = datetime(2027, 1, 1, tzinfo=timezone.utc)
    b._memory = _mem([_commit(3, "person:bob", "the interview", deadline=dl)])
    await b._sync_relational_threads_from_commitments()
    t = (await _threads(pool, "person:bob"))[0]
    assert t["due_at"] == pytest.approx(dl.timestamp())


@pytest.mark.asyncio
async def test_dedup_refreshes_not_duplicates(bridge_prod):
    b, pool = bridge_prod
    b._memory = _mem([_commit(7, "person:alice", "send the report", importance=0.4)])
    await b._sync_relational_threads_from_commitments()
    b._memory.commitments.items[0].importance = 0.9        # same commitment id, higher importance
    await b._sync_relational_threads_from_commitments()
    threads = await _threads(pool, "person:alice")
    assert len(threads) == 1                                # one thread, refreshed not duplicated
    assert threads[0]["salience"] == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_skips_generic_and_empty(bridge_prod):
    b, pool = bridge_prod
    b._memory = _mem([
        _commit(1, "interlocutor", "unidentified speaker"),   # generic fallback → skip
        _commit(2, "", "no requester"),                       # empty requester → skip
        _commit(3, "person:carol", ""),                       # empty description → skip
        _commit(4, "person:dave", "a real hook"),             # kept
    ])
    await b._sync_relational_threads_from_commitments()
    assert await R.get_relationship(pool, owner_agent="", person_ref="interlocutor") is None
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:carol") is None
    assert len(await _threads(pool, "person:dave")) == 1


# ── reconcile + no-reopen ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_reconcile_resolves_closed_commitment(bridge_prod):
    b, pool = bridge_prod
    b._memory = _mem([_commit(5, "person:alice", "send the report")])
    await b._sync_relational_threads_from_commitments()
    assert (await _threads(pool, "person:alice"))[0]["status"] == "open"
    b._memory.commitments.items[0].status = "fulfilled"    # leaves the open set
    await b._sync_relational_threads_from_commitments()
    # resolved as 'closed' (the commitment ENDED) — NOT 'addressed' (which would claim the person engaged)
    assert (await _threads(pool, "person:alice"))[0]["status"] == "closed"


@pytest.mark.asyncio
async def test_breached_commitment_closes_not_addressed(bridge_prod):
    """A breach (the agent FAILED the person) must not read as reciprocated engagement."""
    b, pool = bridge_prod
    b._memory = _mem([_commit(8, "person:alice", "the report")])
    await b._sync_relational_threads_from_commitments()
    b._memory.commitments.items[0].status = "breached"
    await b._sync_relational_threads_from_commitments()
    assert (await _threads(pool, "person:alice"))[0]["status"] == "closed"


@pytest.mark.asyncio
async def test_transient_absence_does_not_resolve_thread(bridge_prod):
    """A still-open commitment that transiently VANISHES from list('open') (a partial/empty read or a
    scope filter — which does NOT raise) must NOT resolve its thread: only affirmative closure
    (fulfilled/breached/abandoned) does. Regression for the irreversible over-resolve hazard."""
    b, pool = bridge_prod
    b._memory = _mem([_commit(5, "person:alice", "send the report")])
    await b._sync_relational_threads_from_commitments()
    assert (await _threads(pool, "person:alice"))[0]["status"] == "open"
    b._memory.commitments.items = []                       # vanished: not open, not in any closed list
    await b._sync_relational_threads_from_commitments()
    assert (await _threads(pool, "person:alice"))[0]["status"] == "open"   # NOT falsely resolved


@pytest.mark.asyncio
async def test_commitment_id_zero_is_not_skipped(bridge_prod):
    b, pool = bridge_prod
    b._memory = _mem([_commit(0, "person:zed", "edge-case id 0")])          # valid BIGSERIAL-adjacent id
    await b._sync_relational_threads_from_commitments()
    threads = await _threads(pool, "person:zed")
    assert len(threads) == 1 and threads[0]["id"] == "commit:0"


@pytest.mark.asyncio
async def test_does_not_reopen_addressed_thread(bridge_prod):
    """A still-open commitment whose follow-up the person already engaged with (thread addressed via
    reciprocation) must NOT be re-nudged — the producer leaves an addressed thread addressed."""
    b, pool = bridge_prod
    b._memory = _mem([_commit(6, "person:alice", "the move")])
    await b._sync_relational_threads_from_commitments()
    await R.resolve_thread(pool, owner_agent="", person_ref="person:alice", thread_id="commit:6")
    assert (await _threads(pool, "person:alice"))[0]["status"] == "addressed"
    await b._sync_relational_threads_from_commitments()     # commitment still open
    assert (await _threads(pool, "person:alice"))[0]["status"] == "addressed"  # not reopened


# ── rate-limit + dormancy ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_rate_limited(bridge_prod, monkeypatch):
    b, pool = bridge_prod
    monkeypatch.setattr(cfg.settings, "companion_thread_sync_interval", 9999.0)
    b._memory = _mem([_commit(1, "person:alice", "first")])
    await b._sync_relational_threads_from_commitments()      # runs (last_sync default 0)
    b._memory.commitments.items.append(_commit(2, "person:bob", "second"))
    await b._sync_relational_threads_from_commitments()      # within interval → skipped
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:bob") is None


@pytest.mark.asyncio
async def test_noop_without_commitments_subsystem(bridge_prod):
    b, pool = bridge_prod
    b._memory = SimpleNamespace()                            # no `commitments` attr
    await b._sync_relational_threads_from_commitments()      # must not raise
    assert pool.rels == []


@pytest.mark.asyncio
async def test_forget_person_purges_relationship_state(bridge_prod):
    """Privacy: a person purge must drop the Relationship row (open-thread commitment summaries,
    contact history) — not just the aliases (finding: personal residue survived forget)."""
    b, pool = bridge_prod
    b._memory = _mem([_commit(1, "person:alice", "send the biopsy results")])
    await b._sync_relational_threads_from_commitments()
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:alice") is not None
    n = await R.forget_person(pool, owner_agent="", refs=["person:alice"])
    assert n >= 1
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:alice") is None


@pytest.mark.asyncio
async def test_noop_when_companion_off(bridge_prod, monkeypatch):
    b, pool = bridge_prod
    monkeypatch.setattr(cfg.settings, "companion_mode", False)   # note_thread/get gated off
    b._memory = _mem([_commit(1, "person:alice", "send the report")])
    await b._sync_relational_threads_from_commitments()
    assert pool.rels == []                                   # nothing written
