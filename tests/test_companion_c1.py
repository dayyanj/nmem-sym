"""Companion C1 — temperament resolution + the durable Relationship model.

Two halves of the C1 foundation that don't touch the drive:
  • Temperament — presets (reserved/balanced/warm) seed the knob bundle; the persona descriptor
    seeds the preset (decision #3); explicit preset and per-knob env override in that order.
  • Relationship persistence — the durable per-person record, exercised over an in-memory fake pool
    that models the ON CONFLICT (owner_agent, person_ref) upsert + COALESCE-leaves-unchanged
    semantics, so the tests prove real contract behaviour (idempotency, temperament-created-once,
    default-off no-op) rather than mock call-counting.
"""
import json

import pytest

from nmem_sym import config as cfg
from nmem_sym import relationships as R


# ══════════════════════════════════════════════════════════════════════════════
# Temperament resolution (config)
# ══════════════════════════════════════════════════════════════════════════════

def test_default_preset_is_balanced_secure_lightly_present():
    s = cfg.SymSettings()
    assert s.companion_temperament == "balanced"
    # a couple of the secure-&-lightly-present anchor values
    assert s.companion_initiative_balance == pytest.approx(0.3)   # human-led
    assert s.companion_warmth_intensity == pytest.approx(0.55)


@pytest.mark.parametrize("persona,expected", [
    ("a warm mentor and close friend", "warm"),
    ("terse analyst, matter-of-fact", "reserved"),
    ("something entirely unclear", "balanced"),   # no cue → balanced fallback
    ("", "balanced"),
])
def test_persona_seeds_the_preset(persona, expected):
    s = cfg.SymSettings(companion_persona=persona)
    assert s.companion_temperament == expected


def test_explicit_preset_beats_persona():
    s = cfg.SymSettings(companion_temperament="reserved", companion_persona="a warm mentor")
    assert s.companion_temperament == "reserved"
    assert s.companion_warmth_intensity == pytest.approx(0.3)      # reserved's warmth


def test_per_knob_override_beats_preset():
    s = cfg.SymSettings(companion_temperament="reserved", companion_warmth_intensity=0.99)
    assert s.companion_warmth_intensity == pytest.approx(0.99)     # explicit knob wins
    assert s.companion_baseline_cadence == pytest.approx(0.2)      # others still from reserved


def test_snapshot_has_preset_and_every_knob(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_temperament", "warm")
    for axis, val in cfg._COMPANION_TEMPERAMENT_PRESETS["warm"].items():
        monkeypatch.setattr(cfg.settings, axis, val)
    snap = cfg.companion_temperament_snapshot()
    assert snap["preset"] == "warm"
    for axis in cfg._COMPANION_KNOB_AXES:
        assert snap[axis] == pytest.approx(cfg._COMPANION_TEMPERAMENT_PRESETS["warm"][axis])


def test_unknown_preset_falls_back_to_balanced():
    s = cfg.SymSettings(companion_temperament="not_a_preset")
    assert s.companion_temperament == "balanced"


# ══════════════════════════════════════════════════════════════════════════════
# Relationship persistence
# ══════════════════════════════════════════════════════════════════════════════

_UPSERT_DEFAULTS = {
    "contact_cadence": 0.0, "reciprocation_ewma": 0.0, "intimacy_level": 0.0, "contact_cost": 0.0,
}


class FakePool:
    """Models symbol_relationships: the ON CONFLICT (owner_agent, person_ref) upsert with COALESCE
    (a NULL param leaves the stored column unchanged on update / takes the column default on insert),
    plus the single-row and roster reads. Rows keep JSONB columns as strings, as asyncpg returns."""

    def __init__(self):
        self.rows: list[dict] = []
        self._seq = 0
        self._clock = 0

    async def execute(self, sql, *args):
        return None  # CREATE TABLE …

    def _find(self, owner, person_ref):
        for r in self.rows:
            if r["owner_agent"] == owner and r["person_ref"] == person_ref:
                return r
        return None

    async def fetchval(self, sql, *args):
        assert "ON CONFLICT (owner_agent, person_ref)" in sql
        (owner, person_ref, last_contact_at, last_reciprocated_at, cadence, recip,
         threads, intimacy, cost, cost_at, temper, meta) = args
        existing = self._find(owner, person_ref)
        if existing is None:
            self._seq += 1
            self._clock += 1
            self.rows.append({
                "id": self._seq, "owner_agent": owner, "person_ref": person_ref,
                "last_contact_at": last_contact_at, "last_reciprocated_at": last_reciprocated_at,
                "contact_cadence": cadence if cadence is not None else 0.0,
                "reciprocation_ewma": recip if recip is not None else 0.0,
                "open_threads": threads if threads is not None else "[]",
                "intimacy_level": intimacy if intimacy is not None else 0.0,
                "contact_cost": cost if cost is not None else 0.0,
                "contact_cost_at": cost_at,
                "temperament": temper if temper is not None else "{}",
                "metadata": meta if meta is not None else "{}",
                "created_at": self._clock, "updated_at": self._clock,
            })
            return True  # (xmax = 0) → inserted
        # UPDATE with COALESCE: a non-None param overwrites, None leaves unchanged.
        def coalesce(new, key):
            if new is not None:
                existing[key] = new
        coalesce(last_contact_at, "last_contact_at")
        coalesce(last_reciprocated_at, "last_reciprocated_at")
        coalesce(cadence, "contact_cadence")
        coalesce(recip, "reciprocation_ewma")
        coalesce(threads, "open_threads")
        coalesce(intimacy, "intimacy_level")
        coalesce(cost, "contact_cost")
        coalesce(cost_at, "contact_cost_at")
        # temperament is CREATED-ONCE — absent from DO UPDATE SET, so NOT coalesced on update.
        coalesce(meta, "metadata")
        self._clock += 1
        existing["updated_at"] = self._clock
        return False  # existing row updated

    async def fetchrow(self, sql, *args):
        owner, person_ref = args
        return self._find(owner, person_ref)

    async def fetch(self, sql, *args):
        owner, limit = args
        rows = [r for r in self.rows if r["owner_agent"] == owner]
        rows.sort(key=lambda r: (r["last_contact_at"] is not None,
                                 r["last_contact_at"] or 0, r["updated_at"]), reverse=True)
        return rows[:limit]


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(R, "_table_ready", False)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)


# ── default-off is a strict no-op ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_disabled_by_default_is_noop(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", False)
    pool = FakePool()
    assert await R.upsert_relationship(pool, owner_agent="a", person_ref="p") is None
    assert await R.get_relationship(pool, owner_agent="a", person_ref="p") is None
    assert await R.all_relationships(pool, owner_agent="a") == []
    assert pool.rows == []


# ── create + seeded temperament ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_upsert_creates_with_seeded_temperament(on, monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_temperament", "warm")
    monkeypatch.setattr(cfg.settings, "companion_warmth_intensity", 0.8)
    pool = FakePool()
    created = await R.upsert_relationship(pool, owner_agent="a", person_ref="alice")
    assert created is True
    rel = await R.get_relationship(pool, owner_agent="a", person_ref="alice")
    assert rel is not None
    assert rel.temperament["preset"] == "warm"
    assert rel.temperament["companion_warmth_intensity"] == pytest.approx(0.8)
    assert rel.open_threads == [] and rel.intimacy_level == 0.0


@pytest.mark.asyncio
async def test_missing_person_ref_skips(on):
    pool = FakePool()
    assert await R.upsert_relationship(pool, owner_agent="a", person_ref="") is None
    assert pool.rows == []


# ── idempotency + COALESCE-leaves-unchanged ───────────────────────────────────

@pytest.mark.asyncio
async def test_upsert_is_idempotent_and_updates_only_given_fields(on):
    pool = FakePool()
    assert await R.upsert_relationship(
        pool, owner_agent="a", person_ref="bob", last_contact_at=100, intimacy_level=0.2) is True
    # second upsert touches only contact_cost — last_contact_at + intimacy must be preserved.
    assert await R.upsert_relationship(
        pool, owner_agent="a", person_ref="bob", contact_cost=0.5) is False
    rel = await R.get_relationship(pool, owner_agent="a", person_ref="bob")
    assert rel.contact_cost == pytest.approx(0.5)
    assert rel.last_contact_at == 100            # unchanged (COALESCE kept it)
    assert rel.intimacy_level == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_temperament_is_created_once(on, monkeypatch):
    """A global temperament retune must NOT rewrite an existing relationship's manner (design §5)."""
    monkeypatch.setattr(cfg.settings, "companion_temperament", "warm")
    monkeypatch.setattr(cfg.settings, "companion_warmth_intensity", 0.8)
    pool = FakePool()
    await R.upsert_relationship(pool, owner_agent="a", person_ref="c")   # born warm
    # retune the global default, then update an unrelated field without passing temperament.
    monkeypatch.setattr(cfg.settings, "companion_temperament", "reserved")
    monkeypatch.setattr(cfg.settings, "companion_warmth_intensity", 0.3)
    await R.upsert_relationship(pool, owner_agent="a", person_ref="c", intimacy_level=0.4)
    rel = await R.get_relationship(pool, owner_agent="a", person_ref="c")
    assert rel.temperament["preset"] == "warm"                          # snapshot preserved
    assert rel.temperament["companion_warmth_intensity"] == pytest.approx(0.8)
    assert rel.intimacy_level == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_open_threads_roundtrip(on):
    pool = FakePool()
    threads = [{"id": "t1", "summary": "the interview tomorrow", "salience": 0.7,
                "due_at": None, "status": "open"}]
    await R.upsert_relationship(pool, owner_agent="a", person_ref="d", open_threads=threads)
    rel = await R.get_relationship(pool, owner_agent="a", person_ref="d")
    assert rel.open_threads == threads
    # stored as a JSON string (as asyncpg returns jsonb) and decoded on read.
    assert isinstance(pool.rows[0]["open_threads"], str)
    assert json.loads(pool.rows[0]["open_threads"]) == threads


# ── reads ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_returns_none_when_absent(on):
    pool = FakePool()
    assert await R.get_relationship(pool, owner_agent="a", person_ref="nobody") is None


@pytest.mark.asyncio
async def test_all_relationships_scoped_to_owner(on):
    pool = FakePool()
    await R.upsert_relationship(pool, owner_agent="a", person_ref="x", last_contact_at=1)
    await R.upsert_relationship(pool, owner_agent="a", person_ref="y", last_contact_at=2)
    await R.upsert_relationship(pool, owner_agent="b", person_ref="z", last_contact_at=3)
    got = await R.all_relationships(pool, owner_agent="a")
    refs = [r.person_ref for r in got]
    assert set(refs) == {"x", "y"}                 # owner-scoped: b's z excluded
    assert refs[0] == "y"                           # most-recently-contacted first
