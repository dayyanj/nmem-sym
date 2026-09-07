"""Outcome surprise — the endogenous "worth saying" generator.

Proves the Stage ① primitive from docs/design/desire-to-communicate.md: the drive
loop forms a per-(source, action_type) expectation (EWMA of achieved strength) and,
when a recorded outcome departs far enough from it, emits an endogenous
``outcome.surprising`` drive event — no timer, no injection.

Stateful fake pool (holds the symbol_outcome_expectations row) so the actual EWMA
arithmetic in surprise.py runs; a drive-event recorder captures what fires.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_events
from nmem_sym.episodes import record_action_outcome
from nmem_sym.surprise import appraise_outcome


# ── stateful fake pool ───────────────────────────────────────────

class FakePool:
    """Minimal asyncpg-shaped pool that actually stores the expectation row so the
    EWMA update/read in surprise.py exercises real arithmetic."""

    def __init__(self):
        self.exp: dict[tuple[str, str], dict] = {}
        self._episode_id = 0

    async def fetchval(self, sql, *args):
        # episodes INSERT ... RETURNING id
        self._episode_id += 1
        return self._episode_id

    async def fetchrow(self, sql, *args):
        if "symbol_outcome_expectations" in sql and "SELECT" in sql:
            row = self.exp.get((args[0], args[1]))
            return dict(row) if row else None
        return None

    async def execute(self, sql, *args):
        if "INSERT INTO symbol_outcome_expectations" in sql:
            self.exp[(args[0], args[1])] = {
                "n": 1, "pred_ewma": args[2], "surprise_ewma": 0.0}
        elif "UPDATE symbol_outcome_expectations" in sql:
            row = self.exp.get((args[0], args[1]))
            if row:
                row["n"] += 1
                row["pred_ewma"] = args[2]
                row["surprise_ewma"] = args[3]
        # CREATE TABLE / other executes → no-op


@pytest.fixture
def surprise_on(monkeypatch):
    """Deterministic thresholds + surprise enabled, independent of env."""
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_enabled", True)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_alpha", 0.3)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_min_samples", 3)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_floor", 0.15)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_z", 2.0)
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)


@pytest.fixture
def events():
    """Capture drive-emitted events synchronously."""
    captured: list[tuple[str, dict]] = []
    handler = lambda et, payload: captured.append((et, payload))  # noqa: E731
    drive_events.drive_on(handler)
    try:
        yield captured
    finally:
        drive_events.drive_off(handler)


def _surprises(events):
    return [p for (et, p) in events if et == "outcome.surprising"]


# ── appraise_outcome directly ────────────────────────────────────

@pytest.mark.asyncio
async def test_first_observation_never_surprises(surprise_on, events):
    pool = FakePool()
    r = await appraise_outcome(pool, source="drive:coherence",
                               action_type="verify", actual_strength=0.9)
    assert r["first_observation"] is True
    assert r["surprising"] is False
    assert _surprises(events) == []               # no expectation existed to violate


@pytest.mark.asyncio
async def test_stable_history_then_letdown_fires_negative(surprise_on, events):
    pool = FakePool()
    src, act = "drive:competence", "recall"
    # Build a settled expectation around 0.9.
    for _ in range(5):
        await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.9)
    assert _surprises(events) == []               # nothing surprising while stable
    # Reality departs hard: predicted ~0.9, achieved 0.0.
    r = await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.0)
    assert r["surprising"] is True
    assert r["valence"] == "negative"
    assert r["signed"] < 0
    fired = _surprises(events)
    assert len(fired) == 1
    assert fired[0]["valence"] == "negative"
    assert fired[0]["source"] == src
    assert fired[0]["delta"] < 0


@pytest.mark.asyncio
async def test_stable_history_then_windfall_fires_positive(surprise_on, events):
    pool = FakePool()
    src, act = "drive:novelty", "explore"
    for _ in range(5):
        await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.2)
    r = await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.95)
    assert r["surprising"] is True
    assert r["valence"] == "positive"             # better than expected is worth saying too
    assert _surprises(events)[0]["delta"] > 0


@pytest.mark.asyncio
async def test_below_min_samples_does_not_fire(surprise_on, events):
    pool = FakePool()
    src, act = "drive:uncertainty", "ground"
    # seed (n=1) then one more (n_prior=1) — a big swing, but too little history.
    await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.9)
    r = await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.0)
    assert r["n_prior"] == 1
    assert r["surprising"] is False               # expectation from <MIN_SAMPLES = noise
    assert _surprises(events) == []


@pytest.mark.asyncio
async def test_small_deviation_below_floor_does_not_fire(surprise_on, events):
    pool = FakePool()
    src, act = "drive:integration", "extract"
    for _ in range(5):
        await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.60)
    r = await appraise_outcome(pool, source=src, action_type=act, actual_strength=0.68)
    assert r["magnitude"] < sym_config.settings.outcome_surprise_floor
    assert r["surprising"] is False               # grain guard: trivial delta stays silent
    assert _surprises(events) == []


# ── through record_action_outcome (the real integration point) ───

@pytest.mark.asyncio
async def test_record_action_outcome_emits_surprise_on_failure(surprise_on, events):
    pool = FakePool()
    src, act = "drive:coherence", "verify"
    # A run of successes at 0.9 forms the expectation via the derived strength path.
    for i in range(5):
        await record_action_outcome(
            pool, proposal_id=f"p{i}", status="success",
            action_type=act, source=src, utility={"task_success": 0.9})
    assert _surprises(events) == []
    # A failure where success was expected: derived actual = 0.0 → big negative surprise.
    eid = await record_action_outcome(
        pool, proposal_id="pX", status="failure",
        action_type=act, source=src, utility={})
    assert eid is not None                         # episode still persisted
    fired = _surprises(events)
    assert len(fired) == 1
    assert fired[0]["valence"] == "negative"
    assert fired[0]["proposal_id"] == "pX"


@pytest.mark.asyncio
async def test_explicit_outcome_strength_overrides_derivation(surprise_on, events):
    pool = FakePool()
    src, act = "drive:competence", "delegate"
    for i in range(5):
        await record_action_outcome(
            pool, proposal_id=f"p{i}", status="success", action_type=act,
            source=src, utility={"task_success": 1.0}, outcome_strength=0.2)
    # Expectation is ~0.2 (from the explicit strength, not task_success=1.0); a
    # success reported with strength 0.9 is the positive surprise.
    await record_action_outcome(
        pool, proposal_id="pX", status="success", action_type=act,
        source=src, utility={"task_success": 1.0}, outcome_strength=0.9)
    fired = _surprises(events)
    assert len(fired) == 1
    assert fired[0]["valence"] == "positive"


@pytest.mark.asyncio
async def test_flag_off_is_byte_identical(monkeypatch, events):
    """With the flag off, record_action_outcome touches no expectation state and emits
    nothing — the pre-surprise path is unchanged."""
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_enabled", False)
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    pool = FakePool()
    for i in range(6):
        await record_action_outcome(
            pool, proposal_id=f"p{i}", status="failure",
            action_type="verify", source="drive:coherence", utility={})
    assert pool.exp == {}                          # never wrote an expectation row
    assert _surprises(events) == []


@pytest.mark.asyncio
async def test_surprise_failure_never_breaks_episode(surprise_on, events):
    """A surprise-path exception must not stop the episode from persisting."""
    class BadOnSurprise(FakePool):
        async def fetchrow(self, sql, *args):
            raise RuntimeError("expectations read down")

    eid = await record_action_outcome(
        BadOnSurprise(), proposal_id="p", status="success",
        action_type="verify", source="drive:coherence", utility={"task_success": 1.0})
    assert eid is not None                         # episode survived the appraisal failure
