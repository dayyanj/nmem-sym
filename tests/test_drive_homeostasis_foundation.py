"""Tests for the drive-homeostasis contract FOUNDATION (docs/drive-homeostasis-intake-design.md
§6-7): the two safe, default-off pieces landed ahead of the full contract —

  1. §6.1/D1 — the event-envelope fix in SymbolBridge._on_drive_event. drive_emit() builds a FLAT
     payload; on_event() reads provenance from event['data'], so today no drive_emit-sourced event
     mints a concern. The flag re-nests inside the adapter ONLY (other drive_on handlers keep the
     flat payload). These tests exercise the REAL adapter path (not hand-built nested data — that is
     exactly what masked the bug), per the codex-review guidance.
  2. §6.0 — interoception_rich_signals adds drive_total_pressures / drive_concern_pressures
     (non-mutating) without touching drive_pressure_mean.

Both flags default OFF ⇒ byte-identical; the off-path tests assert that.
"""
import time

import pytest

from nmem_sym import config
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drive_events import drive_emit, drive_on, drive_off
from nmem_sym.drives import DriveAccumulator
from nmem_sym.interoception import Interoceptor


@pytest.fixture
def acc(monkeypatch):
    monkeypatch.setattr(config.settings, "concerns_enabled", True)
    return DriveAccumulator()


class _AdapterHarness:
    """Minimal stand-in exercising the REAL SymbolBridge adapter + feed_event wiring without
    constructing a full bridge (no graph/pool). This is the exact path a drive_emit() takes:
    drive_on(_on_drive_event) → feed_event → drives.on_event."""
    _on_drive_event = SymbolBridge._on_drive_event
    feed_event = SymbolBridge.feed_event

    def __init__(self, drives):
        self._drives = drives
        self._temporal = None


# A representative FLAT drive_emit payload for extraction.contradiction (subject/object labels +
# the existing_edge_id ref key the coherence/edge_pair ConcernSpec requires), exactly as
# extract.py emits it.
_FLAT = {"subject_label": "a", "object_label": "b",
         "new_edge_type": "is_a", "existing_edge_type": "is_not_a", "existing_edge_id": 7}


def test_envelope_off_is_byte_identical_flat_forward(acc, monkeypatch):
    """OFF (default): the adapter forwards the flat payload, on_event sees empty data → no concern.
    This is the live bug, preserved when the flag is off."""
    monkeypatch.setattr(config.settings, "drive_event_envelope", False)
    h = _AdapterHarness(acc)
    h._on_drive_event("extraction.contradiction", dict(_FLAT))
    assert acc.concerns.count() == 0


def test_envelope_on_nests_and_mints_concern(acc, monkeypatch):
    """ON: the adapter re-nests, on_event sees provenance → the coherence edge_pair concern mints."""
    monkeypatch.setattr(config.settings, "drive_event_envelope", True)
    h = _AdapterHarness(acc)
    h._on_drive_event("extraction.contradiction", dict(_FLAT))
    assert acc.concerns.count() == 1
    c = acc.concerns.top("coherence")
    assert c is not None
    assert c.target_kind == "edge_pair"


def test_envelope_on_event_type_is_authoritative(acc, monkeypatch):
    """ON: a stray 'type' inside data must not override the callback's event_type."""
    monkeypatch.setattr(config.settings, "drive_event_envelope", True)
    h = _AdapterHarness(acc)
    payload = dict(_FLAT, type="bogus.event")
    h._on_drive_event("extraction.contradiction", payload)
    assert acc.concerns.count() == 1
    assert acc.concerns.top("coherence").target_kind == "edge_pair"


def test_envelope_on_missing_ref_key_still_no_concern(acc, monkeypatch):
    """ON but the required ref key is absent → still no concern (nesting doesn't invent provenance)."""
    monkeypatch.setattr(config.settings, "drive_event_envelope", True)
    h = _AdapterHarness(acc)
    h._on_drive_event("extraction.contradiction", {"subject_label": "a"})  # no existing_edge_id
    assert acc.concerns.count() == 0


@pytest.mark.asyncio
async def test_envelope_real_bus_mints_and_siblings_stay_flat(acc, monkeypatch):
    """The real path: register _on_drive_event AND a sibling handler via drive_on, then call the
    actual drive_emit. With the flag ON the concern mints, and the sibling still receives the FLAT
    payload (the adapter builds a new nested dict; it must not mutate the shared payload)."""
    monkeypatch.setattr(config.settings, "drive_event_envelope", True)
    h = _AdapterHarness(acc)
    seen: list[tuple] = []

    def sibling(event_type, data):            # mimics _on_surprise_event / _on_pending_utterance
        seen.append((event_type, dict(data)))

    drive_on(h._on_drive_event)
    drive_on(sibling)
    try:
        await drive_emit("extraction.contradiction", dict(_FLAT))
    finally:
        drive_off(h._on_drive_event)
        drive_off(sibling)

    # envelope minted the concern via the real bus
    assert acc.concerns.count() == 1
    assert acc.concerns.top("coherence").target_kind == "edge_pair"
    # the sibling got the FLAT payload — provenance at top level, NOT nested under 'data'
    assert len(seen) == 1
    _, sib_data = seen[0]
    assert sib_data["existing_edge_id"] == 7
    assert "data" not in sib_data


class _FakePool:
    """Tolerant async pool: every DB read returns a benign default so _collect_signals' DB tail
    (all try/except-guarded) yields defaults and the pre-DB signals we assert on are unaffected."""
    async def fetchval(self, *a, **k):
        return 1

    async def fetchrow(self, *a, **k):
        return None

    async def fetch(self, *a, **k):
        return []


@pytest.mark.asyncio
async def test_rich_signals_off_is_byte_identical(acc, monkeypatch):
    monkeypatch.setattr(config.settings, "interoception_rich_signals", False)
    # seed a coherence concern so a total would differ from diffuse if it were emitted
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 7}, 0.5, "x", 3.0)
    sig = await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert "drive_total_pressures" not in sig
    assert "drive_concern_pressures" not in sig


@pytest.mark.asyncio
async def test_rich_signals_on_adds_total_without_touching_mean(acc, monkeypatch):
    monkeypatch.setattr(config.settings, "interoception_rich_signals", True)
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 7}, 0.5, "x", 3.0)
    sig = await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert "drive_total_pressures" in sig
    assert "drive_concern_pressures" in sig
    # the concern aggregate shows up in TOTAL but the diffuse scalar (and the mean) stay 0
    assert sig["drive_concern_pressures"]["coherence"] == pytest.approx(0.5)
    assert sig["drive_total_pressures"]["coherence"] == pytest.approx(0.5)
    assert sig["drive_pressures"]["coherence"] == pytest.approx(0.0)
    # drive_pressure_mean must remain diffuse-only (all diffuse scalars are 0 here)
    assert sig["drive_pressure_mean"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_rich_signals_on_by_default(acc):
    """§6.0 is default ON (pure observability) — no monkeypatch, the maps are present."""
    sig = await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert "drive_total_pressures" in sig
    assert "drive_concern_pressures" in sig


@pytest.mark.asyncio
async def test_rich_signals_no_concern_store_omits_maps(monkeypatch):
    """No concern store → the maps are safely omitted (getattr guard), no crash."""
    monkeypatch.setattr(config.settings, "interoception_rich_signals", True)
    monkeypatch.setattr(config.settings, "concerns_enabled", False)
    acc = DriveAccumulator()  # concerns is None
    assert acc.concerns is None
    sig = await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert "drive_total_pressures" not in sig


@pytest.mark.asyncio
async def test_rich_signals_saturates_total(acc, monkeypatch):
    """The total saturates at max_pressure (matches _total_pressure)."""
    monkeypatch.setattr(config.settings, "interoception_rich_signals", True)
    maxp = acc.drives["coherence"].params.max_pressure
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 1}, maxp * 2, "x", maxp)
    sig = await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert sig["drive_total_pressures"]["coherence"] == pytest.approx(maxp)


@pytest.mark.asyncio
async def test_rich_signals_read_does_not_clear_acting_guard(acc, monkeypatch):
    """Non-mutation proof: seed a concern with an EXPIRED acting guard; the rich-signals read uses
    aggregate() WITHOUT exclude_guarded_timeout, so is_guarded() (which clears stale guards) is never
    called and the guard survives. If the read used the _fire_pressure path, this guard would clear."""
    monkeypatch.setattr(config.settings, "interoception_rich_signals", True)
    acc.concerns.reinforce("coherence", "edge_pair", {"existing_edge_id": 2}, 0.5, "x", 3.0)
    c = acc.concerns.top("coherence")
    c.acting = True
    c.acting_since = time.monotonic() - 100000  # long-expired for any timeout
    await Interoceptor()._collect_signals(acc, _FakePool(), None)
    assert c.acting is True  # guard NOT cleared → the read was non-mutating
