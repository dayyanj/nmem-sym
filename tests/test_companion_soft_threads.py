"""Companion SOFT 'things that matter' PRODUCER (P2) — a SECOND writer of open_threads beyond P1's
formal commitments.

`bridge._sync_relational_threads_from_person_content` recalls each person's content (entity dossiers
+ person_note), LLM-extracts the soft matters worth returning to (interests, ongoing situations,
preferences), and notes each as a low-salience `matter:<hash>` open thread — so the companion can
follow up on *what matters to the person* (§2.4), not only on explicit promises. Expensive + churn-
prone, so: its own opt-in flag, slow cadence, capped persons/pass, capped soft-threads/person (top-N
by salience), salience under a ceiling below commitments, and ONLY-ADD reconcile (never resolve-on-
absence). The LLM call is monkeypatched here (`_extract_soft_matters`) so the tests are deterministic;
extraction wiring (no backend → []) is covered directly.
"""
from types import SimpleNamespace

import pytest

from nmem_sym import config as cfg
from nmem_sym import relationships as R
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import DriveAccumulator
from tests.test_bridge import make_mock_graph
from tests.test_companion_c2a import RelPool


# ── fakes: the nmem memory layer's recall surface ────────────────────────────────────
class _FakeEntity:
    def __init__(self, by_id):
        self.by_id = dict(by_id)          # person_ref -> [content, ...]

    async def get_by_entity_id(self, entity_id, *, entity_type=None, record_type=None, limit=20):
        return [SimpleNamespace(content=c) for c in self.by_id.get(entity_id, [])][:limit]


class _FakeLtm:
    def __init__(self, notes=None):
        self.notes = dict(notes or {})    # key -> content

    async def get(self, agent_id, key, **kw):
        c = self.notes.get(key)
        return SimpleNamespace(content=c) if c else None


def _mem(by_id, notes=None, with_ltm=True):
    ns = SimpleNamespace(entity=_FakeEntity(by_id))
    if with_ltm:
        ns.ltm = _FakeLtm(notes)
    return ns


@pytest.fixture
def bridge_soft(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(cfg.settings, "companion_soft_threads_enabled", True)
    monkeypatch.setattr(cfg.settings, "companion_soft_thread_sync_interval", 0.0)  # every call runs
    monkeypatch.setattr(cfg.settings, "companion_soft_threads_max_persons", 20)
    monkeypatch.setattr(cfg.settings, "companion_soft_threads_per_person", 3)
    monkeypatch.setattr(cfg.settings, "companion_soft_thread_salience_ceiling", 0.4)
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    monkeypatch.setattr(R, "_table_ready", False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    return b, pool


async def _seed_person(pool, person):
    """A person is on the roster only if a Relationship row exists (all_relationships reads it)."""
    await R.upsert_relationship(pool, owner_agent="", person_ref=person)


async def _threads(pool, person):
    rel = await R.get_relationship(pool, owner_agent="", person_ref=person)
    return rel.open_threads if rel is not None else []


def _soft(threads):
    return [t for t in threads if str(t.get("id") or "").startswith("matter:")]


def _fixed_matters(*matters):
    """A canned _extract_soft_matters stand-in: matters = [(summary, salience), ...]."""
    async def _extract(person_label, content):
        return [{"summary": s, "salience": sal} for s, sal in matters]
    return _extract


# ── projection ───────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_projects_soft_matter_to_thread(bridge_soft, monkeypatch):
    b, pool = bridge_soft
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["Alice has been learning the cello for a year."]})
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("learning the cello", 1.0)))
    await b._sync_relational_threads_from_person_content()
    soft = _soft(await _threads(pool, "person:alice"))
    assert len(soft) == 1
    t = soft[0]
    assert t["id"].startswith("matter:")
    assert t["summary"] == "learning the cello"
    assert t["due_at"] is None                    # soft threads never carry a due_at
    assert t["status"] == "open"


@pytest.mark.asyncio
async def test_salience_scaled_under_ceiling(bridge_soft, monkeypatch):
    """A soft matter's salience is scaled into [0, ceiling] so it sits BELOW a commitment."""
    b, pool = bridge_soft
    await _seed_person(pool, "person:bob")
    b._memory = _mem({"person:bob": ["notes about bob"]})
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("a hobby", 1.0)))  # raw max
    await b._sync_relational_threads_from_person_content()
    t = _soft(await _threads(pool, "person:bob"))[0]
    assert t["salience"] == pytest.approx(0.4)     # ceiling — never reaches a commitment's range
    assert t["salience"] < 0.5                     # below the commitment default salience


@pytest.mark.asyncio
async def test_dedup_stable_id_refreshes(bridge_soft, monkeypatch):
    """Re-extracting the SAME matter for the SAME person refreshes one thread, not a duplicate."""
    b, pool = bridge_soft
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["x"]})
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("learning the cello", 0.5)))
    await b._sync_relational_threads_from_person_content()
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("Learning The Cello", 0.9)))  # same, reworded case
    await b._sync_relational_threads_from_person_content()
    soft = _soft(await _threads(pool, "person:alice"))
    assert len(soft) == 1                          # one thread (normalized id dedups)
    assert soft[0]["salience"] == pytest.approx(0.4 * 0.9)   # refreshed to the newer salience


# ── the hard part: bounded cache + anti-churn ──────────────────────────────────────────
@pytest.mark.asyncio
async def test_caps_soft_threads_per_person_keeping_top_salience(bridge_soft, monkeypatch):
    """More matters than the cap → keep the top-N by salience; the rest are PHYSICALLY DROPPED
    (not left as stale residue that would grow the array)."""
    b, pool = bridge_soft
    monkeypatch.setattr(cfg.settings, "companion_soft_threads_per_person", 2)
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["x"]})
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(
        ("high", 0.9), ("mid", 0.6), ("low", 0.2)))
    await b._sync_relational_threads_from_person_content()
    soft = _soft(await _threads(pool, "person:alice"))
    assert {t["summary"] for t in soft} == {"high", "mid"}   # top-2 kept, "low" removed entirely
    assert len(soft) == 2                                     # array bounded — no stale residue


@pytest.mark.asyncio
async def test_open_threads_array_stays_bounded_under_paraphrase_drift(bridge_soft, monkeypatch):
    """The HIGH review finding: LLM paraphrase drift mints a NEW matter:<hash> each pass, so without
    physical pruning the JSONB grows without bound. Assert the array stays bounded by the cap across
    many passes of distinct-wording matters."""
    b, pool = bridge_soft
    monkeypatch.setattr(cfg.settings, "companion_soft_threads_per_person", 3)
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["x"]})
    for i in range(20):                                       # 20 hourly passes, each a fresh paraphrase
        monkeypatch.setattr(b, "_extract_soft_matters",
                            _fixed_matters((f"the wedding (take {i})", 0.8)))
        await b._sync_relational_threads_from_person_content()
    soft = _soft(await _threads(pool, "person:alice"))
    assert len(soft) <= 3                                     # bounded by the cap, not 20+


@pytest.mark.asyncio
async def test_absent_matter_kept_within_cap(bridge_soft, monkeypatch):
    """A matter the LLM does NOT re-surface this pass is KEPT while it's within the cap (bounded cache,
    not resolve-on-absence) — so a still-relevant interest doesn't vanish the moment the LLM omits it."""
    b, pool = bridge_soft
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["x"]})
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("the wedding", 0.8)))
    await b._sync_relational_threads_from_person_content()
    assert {t["summary"] for t in _soft(await _threads(pool, "person:alice"))} == {"the wedding"}
    # Next pass surfaces something else; both fit under cap=3 → both kept.
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("the new job", 0.7)))
    await b._sync_relational_threads_from_person_content()
    open_soft = [t for t in _soft(await _threads(pool, "person:alice")) if t["status"] == "open"]
    assert {t["summary"] for t in open_soft} == {"the wedding", "the new job"}   # both live


@pytest.mark.asyncio
async def test_addressed_matter_not_reopened(bridge_soft, monkeypatch):
    """A matter the person already ENGAGED (status 'addressed', set by reciprocation) is NOT reopened
    into a fresh nudge when the LLM re-extracts it (mirrors P1's no-reopen guard)."""
    b, pool = bridge_soft
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["x"]})
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("the cello", 0.9)))
    await b._sync_relational_threads_from_person_content()
    tid = _soft(await _threads(pool, "person:alice"))[0]["id"]
    await R.resolve_thread(pool, owner_agent="", person_ref="person:alice", thread_id=tid)  # engaged
    assert _soft(await _threads(pool, "person:alice"))[0]["status"] == "addressed"
    await b._sync_relational_threads_from_person_content()     # LLM re-extracts the same matter
    soft = _soft(await _threads(pool, "person:alice"))
    assert len(soft) == 1
    assert soft[0]["status"] == "addressed"                    # NOT reopened to a fresh nudge


@pytest.mark.asyncio
async def test_ceiling_zero_disables_pass_without_llm(bridge_soft, monkeypatch):
    """A zero salience ceiling scales every matter to 0 → skip the whole pass BEFORE any LLM call
    (cost guard), rather than calling the LLM and dropping every result."""
    b, pool = bridge_soft
    monkeypatch.setattr(cfg.settings, "companion_soft_thread_salience_ceiling", 0.0)
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["x"]})
    called = {"n": 0}
    async def _spy(person_label, content):
        called["n"] += 1
        return [{"summary": "x", "salience": 0.9}]
    monkeypatch.setattr(b, "_extract_soft_matters", _spy)
    await b._sync_relational_threads_from_person_content()
    assert called["n"] == 0
    assert _soft(await _threads(pool, "person:alice")) == []


# ── recall surface ────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_recall_joins_entity_and_ltm(bridge_soft):
    b, pool = bridge_soft
    b._agent_id = "agent_a"                          # a named owner → the LTM person_note is reachable
    b._memory = _mem({"person:alice": ["dossier one", "dossier two"]},
                     notes={"conversations_with_person:alice": "About Alice: the note"})
    text = await b._recall_person_content("person:alice")
    assert "dossier one" in text and "dossier two" in text and "About Alice: the note" in text


@pytest.mark.asyncio
async def test_no_content_skips_extraction(bridge_soft, monkeypatch):
    """A person with no recalled content is skipped WITHOUT an LLM call (cost guard)."""
    b, pool = bridge_soft
    await _seed_person(pool, "person:ghost")
    b._memory = _mem({})                            # no entity records for anyone
    called = {"n": 0}
    async def _spy(person_label, content):
        called["n"] += 1
        return []
    monkeypatch.setattr(b, "_extract_soft_matters", _spy)
    await b._sync_relational_threads_from_person_content()
    assert called["n"] == 0                          # never invoked the extractor
    assert _soft(await _threads(pool, "person:ghost")) == []


@pytest.mark.asyncio
async def test_recall_failopen_without_ltm(bridge_soft):
    """No ltm tier on the memory object → entity dossiers still carry recall (fail-open)."""
    b, pool = bridge_soft
    b._memory = _mem({"person:alice": ["just the dossier"]}, with_ltm=False)
    text = await b._recall_person_content("person:alice")
    assert text == "just the dossier"


# ── caps, cadence, dormancy, gating ─────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_max_persons_caps_llm_calls(bridge_soft, monkeypatch):
    b, pool = bridge_soft
    monkeypatch.setattr(cfg.settings, "companion_soft_threads_max_persons", 1)
    for p in ("person:a", "person:b", "person:c"):
        await _seed_person(pool, p)
    b._memory = _mem({"person:a": ["x"], "person:b": ["x"], "person:c": ["x"]})
    seen = []
    async def _spy(person_label, content):
        seen.append(person_label)
        return []
    monkeypatch.setattr(b, "_extract_soft_matters", _spy)
    await b._sync_relational_threads_from_person_content()
    assert len(seen) == 1                            # only one person processed this pass


@pytest.mark.asyncio
async def test_rate_limited(bridge_soft, monkeypatch):
    b, pool = bridge_soft
    monkeypatch.setattr(cfg.settings, "companion_soft_thread_sync_interval", 9999.0)
    await _seed_person(pool, "person:alice")
    b._memory = _mem({"person:alice": ["x"]})
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("first", 0.9)))
    await b._sync_relational_threads_from_person_content()   # runs (last_sync default 0)
    monkeypatch.setattr(b, "_extract_soft_matters", _fixed_matters(("second", 0.9)))
    await b._sync_relational_threads_from_person_content()   # within interval → skipped
    assert {t["summary"] for t in _soft(await _threads(pool, "person:alice"))} == {"first"}


@pytest.mark.asyncio
async def test_dormant_without_entity_tier(bridge_soft):
    b, pool = bridge_soft
    await _seed_person(pool, "person:alice")
    b._memory = SimpleNamespace()                    # no `entity` attr
    await b._sync_relational_threads_from_person_content()   # must not raise
    assert _soft(await _threads(pool, "person:alice")) == []


@pytest.mark.asyncio
async def test_skips_generic_requester(bridge_soft, monkeypatch):
    b, pool = bridge_soft
    await _seed_person(pool, "interlocutor")
    b._memory = _mem({"interlocutor": ["some content"]})
    called = {"n": 0}
    async def _spy(person_label, content):
        called["n"] += 1
        return [{"summary": "x", "salience": 0.5}]
    monkeypatch.setattr(b, "_extract_soft_matters", _spy)
    await b._sync_relational_threads_from_person_content()
    assert called["n"] == 0                          # the generic non-person is skipped


@pytest.mark.asyncio
async def test_extract_returns_empty_without_backend(bridge_soft, monkeypatch):
    """The real extractor short-circuits to [] when no vLLM backend is configured (no crash, no call)."""
    b, pool = bridge_soft                             # graph.vllm_backends = None
    monkeypatch.setattr(cfg.settings, "vllm_backends", [])   # and no config fallback backend
    out = await b._extract_soft_matters("person:alice", "content that matters")
    assert out == []
